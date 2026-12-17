//! Git hooks that review a commit or a push as it leaves the checkout.
//! `hooks install` writes one small script per hook. Git runs it, and it calls
//! `hook run`, which reviews exactly what the commit or push adds and applies
//! the developer's exit policy. A review that did not complete is printed as
//! not reviewed, never as clean.

use std::fmt::Write as _;
use std::io::IsTerminal as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context as _, bail};
use clap::{Args, Subcommand, ValueEnum};
use secrecy::SecretString;
use tokio::io::AsyncReadExt as _;
use url::Url;
use uuid::Uuid;

use crate::api::{Api, Http};
use crate::git::{self, LocalChanges, LocalSelection};
use crate::model::{
    Assessment, CodeAssessment, Finding, PatchReviewRequest, ReviewDetail, TriggerSource,
};
use crate::origin::Origin;
use crate::outcome::{self, Outcome};
use crate::render::location;
use crate::severity::Severity;
use crate::text::one_line;
use crate::{RepositoryArgs, Verdict, connect, connected_repository, preflight, read_review, say};

/// Identifies a script this CLI wrote. Uninstall removes a hook only when its
/// whole text is the script this version writes, so an edited hook stays.
const MARKER: &str =
    "# Installed by `proofline hooks install`; `proofline hooks uninstall` removes it.";
/// The most refs one push reviews; the rest print as not reviewed.
const MAX_PUSH_REFS: usize = 3;
const MAX_TIMEOUT_SECONDS: u64 = 1_800;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum Hook {
    PreCommit,
    PrePush,
}

impl Hook {
    const ALL: [Self; 2] = [Self::PreCommit, Self::PrePush];

    const fn name(self) -> &'static str {
        match self {
            Self::PreCommit => "pre-commit",
            Self::PrePush => "pre-push",
        }
    }

    const fn action(self) -> &'static str {
        match self {
            Self::PreCommit => "commit",
            Self::PrePush => "push",
        }
    }

    const fn trigger_source(self) -> TriggerSource {
        match self {
            Self::PreCommit => TriggerSource::HookPreCommit,
            Self::PrePush => TriggerSource::HookPrePush,
        }
    }

    const fn default_timeout_seconds(self) -> u64 {
        match self {
            Self::PreCommit => 60,
            Self::PrePush => 300,
        }
    }

    /// The line a hook managed by another tool needs.
    fn line(self) -> String {
        format!("proofline hook run {} \"$@\"", self.name())
    }

    fn script(self) -> String {
        let (name, action) = (self.name(), self.action());
        format!(
            "#!/bin/sh\n\
             {MARKER}\n\
             if ! command -v proofline >/dev/null 2>&1; then\n\
             \x20 echo 'proofline is not on PATH, so Proofline did not review this {action}.' >&2\n\
             \x20 [ \"$(git config --get proofline.hook.{name}.onIncomplete)\" = block ] && exit 1\n\
             \x20 exit 0\n\
             fi\n\
             exec {}\n",
            self.line()
        )
    }
}

#[derive(Debug, Args)]
pub(crate) struct HooksArgs {
    #[command(subcommand)]
    action: HooksAction,
}

#[derive(Debug, Subcommand)]
enum HooksAction {
    /// Write hook scripts into this repository's hooks directory.
    Install(Selection),
    /// Remove the hook scripts `hooks install` wrote.
    Uninstall(Selection),
}

/// Which hooks to act on; neither flag means both.
#[derive(Debug, Args)]
struct Selection {
    /// The pre-commit hook.
    #[arg(long)]
    pre_commit: bool,
    /// The pre-push hook.
    #[arg(long)]
    pre_push: bool,
}

impl Selection {
    fn hooks(&self) -> Vec<Hook> {
        Hook::ALL
            .into_iter()
            .filter(|hook| match hook {
                _ if !self.pre_commit && !self.pre_push => true,
                Hook::PreCommit => self.pre_commit,
                Hook::PrePush => self.pre_push,
            })
            .collect()
    }
}

#[derive(Debug, Args)]
pub(crate) struct HookArgs {
    /// Source provider. Hosts starting with `gitlab.` default to GitLab.
    /// Other hosts default to GitHub. Set gitlab for a custom GitLab hostname.
    #[arg(long, env = "PROOFLINE_SOURCE_PROVIDER")]
    source_provider: Option<crate::SourceProvider>,
    #[command(subcommand)]
    action: HookAction,
}

#[derive(Debug, Subcommand)]
enum HookAction {
    /// Review what the commit or push adds and apply the hook's exit policy.
    Run {
        hook: Hook,
        /// The arguments Git passes to the hook.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
}

/// A tool that writes this repository's hook scripts itself, so a script
/// written beside it would be replaced or never run.
#[derive(Debug)]
enum Manager {
    /// pre-commit or prek, configured in this file.
    PreCommit(PathBuf),
    /// lefthook, configured in this file.
    Lefthook(PathBuf),
    /// Husky 9 runs each `NAME` script in this directory.
    Husky(PathBuf),
    /// Another `core.hooksPath`, such as a shared hooks directory.
    HooksPath(String),
}

const PRE_COMMIT_CONFIGS: [&str; 2] = [".pre-commit-config.yaml", ".pre-commit-config.yml"];
const LEFTHOOK_CONFIGS: [&str; 8] = [
    "lefthook.yml",
    ".lefthook.yml",
    "lefthook.yaml",
    ".lefthook.yaml",
    "lefthook.toml",
    ".lefthook.toml",
    "lefthook.json",
    ".lefthook.json",
];

async fn manager(here: &Path) -> anyhow::Result<Option<Manager>> {
    if let Some(path) = git::config(here, "core.hooksPath").await? {
        let dir = git::hooks_dir(here).await?;
        // Husky 9 points Git at `.husky/_`, whose runner `h` calls `.husky/NAME`.
        if dir.file_name().is_some_and(|name| name == "_")
            && tokio::fs::try_exists(dir.join("h")).await.unwrap_or(false)
            && let Some(parent) = dir.parent()
        {
            return Ok(Some(Manager::Husky(parent.to_owned())));
        }
        return Ok(Some(Manager::HooksPath(path)));
    }
    let root = PathBuf::from(git::top_level(here).await?);
    let found = async |names: &[&str]| {
        for name in names {
            let path = root.join(name);
            if tokio::fs::try_exists(&path).await.unwrap_or(false) {
                return Some(path);
            }
        }
        None
    };
    if let Some(path) = found(&PRE_COMMIT_CONFIGS).await {
        return Ok(Some(Manager::PreCommit(path)));
    }
    Ok(found(&LEFTHOOK_CONFIGS).await.map(Manager::Lefthook))
}

/// The `repos:` entry that runs `hooks` under pre-commit or prek.
fn pre_commit_entry(hooks: &[Hook]) -> String {
    let mut entry = "  - repo: local\n    hooks:\n".to_owned();
    for hook in hooks {
        let name = hook.name();
        let _ = write!(
            entry,
            "      - id: proofline-{name}\n\
             \x20       name: Proofline\n\
             \x20       entry: proofline hook run {name}\n\
             \x20       language: system\n\
             \x20       stages: [{name}]\n\
             \x20       pass_filenames: false\n\
             \x20       always_run: true\n\
             \x20       require_serial: true\n\
             \x20       verbose: true\n"
        );
    }
    entry
}

/// The lefthook commands that run `hooks`, written in the syntax of the
/// config at `path`. Without `use_stdin`, lefthook keeps Git's push input
/// from a pre-push command.
fn lefthook_entry(path: &Path, hooks: &[Hook]) -> String {
    let format = path.extension().and_then(|extension| extension.to_str());
    let mut entries = Vec::new();
    for hook in hooks {
        let name = hook.name();
        let run = match hook {
            Hook::PreCommit => "proofline hook run pre-commit",
            Hook::PrePush => "proofline hook run pre-push {1} {2}",
        };
        let stdin = *hook == Hook::PrePush;
        entries.push(match format {
            Some("toml") => format!(
                "[{name}.commands.proofline]\nrun = \"{run}\"{}",
                if stdin { "\nuse_stdin = true" } else { "" }
            ),
            Some("json") => format!(
                "\"{name}\": {{ \"commands\": {{ \"proofline\": {{ \"run\": \"{run}\"{} }} }} }}",
                if stdin { ", \"use_stdin\": true" } else { "" }
            ),
            _ => format!(
                "{name}:\n  commands:\n    proofline:\n      run: {run}{}",
                if stdin { "\n      use_stdin: true" } else { "" }
            ),
        });
    }
    entries.join(if format == Some("json") { ",\n" } else { "\n" })
}

/// What to tell the developer when a manager owns the hooks; `None` when the
/// manager runs plain scripts this CLI can write.
async fn manager_hint(manager: &Manager, hooks: &[Hook]) -> anyhow::Result<Option<String>> {
    let (path, tool, command) = match manager {
        Manager::Husky(_) => return Ok(None),
        Manager::HooksPath(path) => {
            let lines: Vec<String> = hooks
                .iter()
                .map(|hook| {
                    format!(
                        "core.hooksPath is {}, so nothing was written. Add this line to its {} hook: {}",
                        one_line(path),
                        hook.name(),
                        hook.line()
                    )
                })
                .collect();
            return Ok(Some(lines.join("\n")));
        }
        Manager::PreCommit(path) => (
            path,
            "pre-commit",
            format!(
                "pre-commit install {}",
                hooks
                    .iter()
                    .map(|hook| format!("--hook-type {}", hook.name()))
                    .collect::<Vec<_>>()
                    .join(" ")
            ),
        ),
        Manager::Lefthook(path) => (path, "lefthook", "lefthook install".to_owned()),
    };
    let text = tokio::fs::read_to_string(path)
        .await
        .with_context(|| format!("could not read {}", path.display()))?;
    let file = path.file_name().map_or_else(
        || path.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    );
    let missing: Vec<Hook> = hooks
        .iter()
        .copied()
        .filter(|hook| !text.contains(&format!("proofline hook run {}", hook.name())))
        .collect();
    if missing.is_empty() {
        let mut hint = format!(
            "{file} already runs Proofline, so nothing was written. Run `{command}` if {tool} has not installed these hooks yet."
        );
        // Matches `use_stdin: true`, `use_stdin = true` and `"use_stdin": true`.
        let compact: String = text
            .chars()
            .filter(|c| !c.is_whitespace() && *c != '"')
            .collect();
        if matches!(manager, Manager::Lefthook(_))
            && hooks.contains(&Hook::PrePush)
            && !compact.contains("use_stdin:true")
            && !compact.contains("use_stdin=true")
        {
            hint.push_str(
                "\nlefthook gives a pre-push command Git's push input only with `use_stdin: true`. Add it to the Proofline pre-push command, or Proofline cannot review a push.",
            );
        }
        return Ok(Some(hint));
    }
    let (place, entry) = match manager {
        Manager::PreCommit(_) => (" under `repos:`", pre_commit_entry(&missing)),
        _ => ("", lefthook_entry(path, &missing)),
    };
    let prek = if matches!(manager, Manager::PreCommit(_)) {
        " (prek takes the same command)"
    } else {
        ""
    };
    Ok(Some(format!(
        "{file} configures {tool}, which owns this repository's Git hooks, so nothing was written. Add this{place}, then run `{command}`{prek}:\n{}",
        entry.trim_end()
    )))
}

pub(crate) async fn manage(args: HooksArgs) -> anyhow::Result<()> {
    let here = Path::new(".");
    let (selection, installing) = match &args.action {
        HooksAction::Install(selection) => (selection, true),
        HooksAction::Uninstall(selection) => (selection, false),
    };
    let hooks = selection.hooks();
    let dir = match manager(here).await? {
        Some(Manager::Husky(dir)) => dir,
        Some(manager) if installing => {
            if let Some(hint) = manager_hint(&manager, &hooks).await? {
                say(&hint);
            }
            return Ok(());
        }
        Some(Manager::PreCommit(path) | Manager::Lefthook(path)) => {
            // Scripts from an install before the manager was set up still run
            // until removed. Anything else in the directory is the manager's.
            let native = git::hooks_dir(here).await?;
            for hook in hooks {
                if tokio::fs::read(native.join(hook.name()))
                    .await
                    .is_ok_and(|existing| existing == hook.script().as_bytes())
                {
                    uninstall(&native, hook).await?;
                }
            }
            say(&format!(
                "{} runs this repository's hooks. Remove the Proofline entries from it to stop Proofline's hooks.",
                path.display()
            ));
            return Ok(());
        }
        _ => git::hooks_dir(here).await?,
    };
    for hook in hooks {
        if installing {
            install(&dir, hook).await?;
        } else {
            uninstall(&dir, hook).await?;
        }
    }
    Ok(())
}

async fn install(dir: &Path, hook: Hook) -> anyhow::Result<()> {
    let path = dir.join(hook.name());
    let script = hook.script();
    match tokio::fs::read(&path).await {
        Ok(existing) if existing == script.as_bytes() => say(&format!(
            "The {} hook at {} is already installed.",
            hook.name(),
            path.display()
        )),
        Ok(existing)
            if String::from_utf8_lossy(&existing)
                .contains(&format!("proofline hook run {}", hook.name())) =>
        {
            say(&format!(
                "{} already runs Proofline, so it was left unchanged.",
                path.display()
            ));
        }
        Ok(_) => say(&format!(
            "{} already exists, so it was left unchanged. Add this line to it: {}",
            path.display(),
            hook.line()
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            write_executable(&path, &script).await?;
            say(&format!(
                "Installed the {} hook at {}.",
                hook.name(),
                path.display()
            ));
        }
        Err(error) => {
            return Err(error).with_context(|| format!("could not read {}", path.display()));
        }
    }
    Ok(())
}

async fn write_executable(path: &Path, script: &str) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("could not create {}", parent.display()))?;
    }
    let mut options = tokio::fs::OpenOptions::new();
    // Never replace a hook that appeared since it was read.
    options.write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o755);
    let mut file = options
        .open(path)
        .await
        .with_context(|| format!("could not create {}", path.display()))?;
    tokio::io::AsyncWriteExt::write_all(&mut file, script.as_bytes())
        .await
        .with_context(|| format!("could not write {}", path.display()))
}

async fn uninstall(dir: &Path, hook: Hook) -> anyhow::Result<()> {
    let path = dir.join(hook.name());
    match tokio::fs::read(&path).await {
        Ok(existing) if existing == hook.script().as_bytes() => {
            tokio::fs::remove_file(&path)
                .await
                .with_context(|| format!("could not remove {}", path.display()))?;
            say(&format!(
                "Removed the {} hook at {}.",
                hook.name(),
                path.display()
            ));
        }
        Ok(_) => say(&format!(
            "{} is not the script `proofline hooks install` writes, so it was left unchanged.",
            path.display()
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => say(&format!(
            "No {} hook is installed at {}.",
            hook.name(),
            path.display()
        )),
        Err(error) => {
            return Err(error).with_context(|| format!("could not read {}", path.display()));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Warn,
    Block,
}

/// The developer's choices for one hook, from `git config`.
#[derive(Debug)]
struct Settings {
    mode: Mode,
    /// The severity at or above which `block` refuses.
    fail_on: Severity,
    on_incomplete: Mode,
    timeout: Duration,
}

async fn settings(dir: &Path, hook: Hook) -> anyhow::Result<Settings> {
    let value = async |name: &str| {
        let key = format!("proofline.hook.{}.{name}", hook.name());
        git::config(dir, &key).await.map(|value| (key, value))
    };
    let mode = |(key, value): (String, Option<String>)| match value.as_deref() {
        None | Some("warn") => Ok(Mode::Warn),
        Some("block") => Ok(Mode::Block),
        Some(other) => bail!("{key} is {:?}; set it to warn or block", one_line(other)),
    };
    let (key_fail_on, fail_on) = value("failOn").await?;
    let fail_on = match fail_on {
        None => Severity::Serious,
        Some(raw) => Severity::parse_threshold(&raw).with_context(|| {
            format!(
                "{key_fail_on} is {:?}; set it to SERIOUS or WARNING",
                one_line(&raw)
            )
        })?,
    };
    let (key_timeout, timeout) = value("timeout").await?;
    let seconds = match timeout {
        None => hook.default_timeout_seconds(),
        Some(raw) => raw
            .parse::<u64>()
            .ok()
            .filter(|seconds| *seconds <= MAX_TIMEOUT_SECONDS)
            .with_context(|| {
                format!(
                    "{key_timeout} is {:?}; set it to a number of seconds up to {MAX_TIMEOUT_SECONDS}",
                    one_line(&raw)
                )
            })?,
    };
    Ok(Settings {
        mode: mode(value("mode").await?)?,
        fail_on,
        on_incomplete: mode(value("onIncomplete").await?)?,
        timeout: Duration::from_secs(seconds),
    })
}

/// One ref line of Git's pre-push input that a push creates or updates.
#[derive(Debug, PartialEq, Eq)]
struct PushedRef {
    remote_ref: String,
    local_sha: String,
    remote_sha: String,
}

fn is_zero(sha: &str) -> bool {
    !sha.is_empty() && sha.bytes().all(|byte| byte == b'0')
}

/// The refs a push creates or updates, from `<local ref> <local sha> <remote
/// ref> <remote sha>` lines, without deletions and pushes to tags, which
/// carry no change to review. The remote ref says what a line updates:
/// `HEAD:refs/tags/v1` pushes a tag, and a tag pushed to `refs/heads/release`
/// creates a branch.
fn pushed_refs(input: &str) -> anyhow::Result<Vec<PushedRef>> {
    let mut refs = Vec::new();
    for line in input.lines().filter(|line| !line.trim().is_empty()) {
        let fields: Vec<&str> = line.split(' ').collect();
        let [_, local_sha, remote_ref, remote_sha] = fields.as_slice() else {
            bail!(
                "Git's pre-push input has a line Proofline cannot read: {:?}",
                one_line(line)
            );
        };
        if is_zero(local_sha) || remote_ref.starts_with("refs/tags/") {
            continue;
        }
        refs.push(PushedRef {
            remote_ref: (*remote_ref).to_owned(),
            local_sha: (*local_sha).to_owned(),
            remote_sha: (*remote_sha).to_owned(),
        });
    }
    Ok(refs)
}

/// The one push pre-commit and prek describe to a pre-push hook. They keep
/// Git's ref lines from the hook and set these variables instead, for the
/// first branch of the push only.
#[derive(Debug, Default)]
struct PreCommitPush {
    from_ref: Option<String>,
    to_ref: Option<String>,
    local_branch: Option<String>,
    remote_branch: Option<String>,
    remote_name: Option<String>,
    remote_url: Option<String>,
}

impl PreCommitPush {
    fn from_env() -> Option<Self> {
        let var = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
        (var("PRE_COMMIT").as_deref() == Some("1")).then(|| Self {
            from_ref: var("PRE_COMMIT_FROM_REF"),
            to_ref: var("PRE_COMMIT_TO_REF"),
            local_branch: var("PRE_COMMIT_LOCAL_BRANCH"),
            remote_branch: var("PRE_COMMIT_REMOTE_BRANCH"),
            remote_name: var("PRE_COMMIT_REMOTE_NAME"),
            remote_url: var("PRE_COMMIT_REMOTE_URL"),
        })
    }
}

/// What a pre-push hook learns about the push.
#[derive(Debug, PartialEq, Eq)]
enum PushInput {
    Refs(Vec<PushedRef>),
    /// The hook manager kept the push from the hook, and how to fix that.
    Hidden(&'static str),
}

/// Git's ref lines decide when the hook has them. `stdin` is `None` when it
/// is a terminal, which Git never gives a pre-push hook: reading it would
/// wait for the developer to type.
fn push_input(
    stdin: Option<&str>,
    pre_commit: Option<&PreCommitPush>,
) -> anyhow::Result<PushInput> {
    if let Some(lines) = stdin.filter(|lines| !lines.trim().is_empty()) {
        return pushed_refs(lines).map(PushInput::Refs);
    }
    if let Some(push) = pre_commit {
        let not_a_push = PushInput::Hidden(
            "pre-commit ran the hook without the pushed commits. Give the hook `stages: [pre-push]` and let `git push` run it",
        );
        let Some(remote_ref) = &push.remote_branch else {
            return Ok(not_a_push);
        };
        // pre-commit names only the first ref of a push, even a tag, so the
        // branches pushed with a tag cannot be seen.
        if remote_ref.starts_with("refs/tags/") {
            return Ok(PushInput::Hidden(
                "pre-commit passed only a tag, so branches pushed with it cannot be reviewed. Push tags on their own",
            ));
        }
        let (local, remote_sha) = match (&push.from_ref, &push.to_ref, &push.local_branch) {
            // For a new branch, pre-commit names the parent of its first new commit.
            (Some(from_ref), Some(to_ref), _) => (to_ref, from_ref.clone()),
            // For a push from a root commit, prek names only the commit pushed
            // and pre-commit only the branches.
            (None, Some(to_ref), _) => (to_ref, "0".repeat(40)),
            (None, None, Some(local_branch)) => (local_branch, "0".repeat(40)),
            _ => return Ok(not_a_push),
        };
        return Ok(PushInput::Refs(vec![PushedRef {
            remote_ref: remote_ref.clone(),
            local_sha: local.clone(),
            remote_sha,
        }]));
    }
    if stdin.is_none() {
        return Ok(PushInput::Hidden(
            "Git's push input did not reach the hook. With lefthook, set `use_stdin: true` on the Proofline command",
        ));
    }
    Ok(PushInput::Refs(Vec::new()))
}

/// What one hook reviews: the staged patch, or one pushed branch.
#[derive(Debug)]
struct Subject {
    label: String,
    changes: Result<LocalChanges, String>,
}

/// What one subject came to.
#[derive(Debug)]
enum Report {
    /// The selection matches its base.
    Nothing,
    /// No review result, and why.
    Unreviewed(String),
    /// The review as last read; `state` is `None` while it runs.
    Read {
        review_id: Uuid,
        url: Url,
        detail: Box<ReviewDetail>,
        state: Option<Outcome>,
    },
}

/// The subjects to review, and how many pushed branches were left out.
async fn subjects(
    hook: Hook,
    here: &Path,
    remote: &str,
    pre_commit: Option<&PreCommitPush>,
) -> anyhow::Result<(Vec<Subject>, usize)> {
    match hook {
        Hook::PreCommit => Ok((
            vec![Subject {
                label: "the staged changes".to_owned(),
                changes: git::local_changes(here, remote, LocalSelection::Staged, None)
                    .await
                    .map_err(|error| error.to_string()),
            }],
            0,
        )),
        Hook::PrePush => {
            let mut input = String::new();
            let terminal = std::io::stdin().is_terminal();
            if !terminal {
                tokio::io::stdin()
                    .read_to_string(&mut input)
                    .await
                    .context("could not read Git's pre-push input")?;
            }
            let pushed = match push_input((!terminal).then_some(&*input), pre_commit)? {
                PushInput::Refs(pushed) => pushed,
                PushInput::Hidden(reason) => {
                    let label = "this push".to_owned();
                    return Ok((
                        vec![Subject {
                            label,
                            changes: Err(reason.to_owned()),
                        }],
                        0,
                    ));
                }
            };
            let skipped = pushed.len().saturating_sub(MAX_PUSH_REFS);
            let mut subjects = Vec::new();
            for pushed in pushed.into_iter().take(MAX_PUSH_REFS) {
                let changes = async {
                    let local = match git::commit_sha(&pushed.local_sha) {
                        Ok(sha) => sha,
                        Err(_) => git::commit(here, &pushed.local_sha).await?,
                    };
                    let base = if is_zero(&pushed.remote_sha) {
                        git::new_branch_base(here, remote, &local).await?
                    } else {
                        pushed.remote_sha
                    };
                    git::range_changes(here, &base, &local).await
                }
                .await
                .map_err(|error| error.to_string());
                subjects.push(Subject {
                    label: pushed
                        .remote_ref
                        .strip_prefix("refs/heads/")
                        .unwrap_or(&pushed.remote_ref)
                        .to_owned(),
                    changes,
                });
            }
            Ok((subjects, skipped))
        }
    }
}

pub(crate) async fn run(
    args: HookArgs,
    origin: Origin,
    token: Option<SecretString>,
    org: Option<Uuid>,
) -> anyhow::Result<Verdict> {
    let source_provider = args.source_provider;
    let HookAction::Run { hook, args } = args.action;
    let action = hook.action();
    if std::env::var("PROOFLINE_HOOK").is_ok_and(|value| value == "off") {
        say(&format!(
            "PROOFLINE_HOOK=off, so Proofline did not review this {action}."
        ));
        return Ok(Verdict::Done);
    }
    let here = Path::new(".");
    let settings = settings(here, hook).await?;
    let deadline = tokio::time::Instant::now() + settings.timeout;
    let pre_commit = (hook == Hook::PrePush)
        .then(PreCommitPush::from_env)
        .flatten();
    let pre_commit = pre_commit.as_ref();
    // Git passes a pre-push hook the remote's name and URL; the URL names the
    // repository even when the push goes to a URL rather than a remote.
    let remote = args
        .first()
        .or_else(|| pre_commit.and_then(|push| push.remote_name.as_ref()))
        .map_or("origin", String::as_str);
    let repository = RepositoryArgs {
        repo: args
            .get(1)
            .or_else(|| pre_commit.and_then(|push| push.remote_url.as_ref()))
            .filter(|url| url.contains(':'))
            .cloned(),
        source_provider,
        remote: remote.to_owned(),
    };
    let (subjects, skipped) = subjects(hook, here, remote, pre_commit).await?;
    let mut reports = Vec::new();
    let mut api: Option<Result<Api, String>> = None;
    for subject in subjects {
        let report = match ready(subject.changes) {
            Err(report) => report,
            Ok(changes) => {
                // Connect once, and only when something needs a review.
                let connection = match api.take() {
                    Some(connection) => connection,
                    None => match Http::new(origin.clone()) {
                        Ok(http) => connect(http, token.clone(), org)
                            .await
                            .map_err(|error| format!("{error:#}")),
                        Err(error) => Err(error.to_string()),
                    },
                };
                let report = match &connection {
                    Ok(api) => request(api, &repository, hook, changes, deadline).await,
                    Err(error) => Report::Unreviewed(error.clone()),
                };
                api = Some(connection);
                report
            }
        };
        reports.push((subject.label, report));
    }
    Ok(conclude(hook, &settings, &reports, skipped))
}

/// The changes, once they are known to need a review and pass the local
/// refusals that run before any upload.
fn ready(changes: Result<LocalChanges, String>) -> Result<LocalChanges, Report> {
    let changes = changes.map_err(Report::Unreviewed)?;
    if changes.files() == 0 {
        return Err(Report::Nothing);
    }
    preflight::check(&changes, &[]).map_err(|error| Report::Unreviewed(error.to_string()))?;
    Ok(changes)
}

async fn request(
    api: &Api,
    repository: &RepositoryArgs,
    hook: Hook,
    changes: LocalChanges,
    deadline: tokio::time::Instant,
) -> Report {
    let requested = async {
        let (_, repository_id) = connected_repository(api, repository).await?;
        let request = PatchReviewRequest {
            base_commit_sha: changes.base_commit_sha,
            patch: changes.patch,
            trigger_source: Some(hook.trigger_source()),
            verify_finding_ids: Vec::new(),
        };
        let requested = api.request_patch_review(repository_id, &request).await?;
        let (_, detail, state) = read_review(api, requested.review_id, Some(deadline), false)
            .await?
            .context("Proofline did not answer a read of the review before the deadline")?;
        anyhow::Ok((requested.review_id, detail, state))
    };
    match requested.await {
        Ok((review_id, detail, state)) => Report::Read {
            review_id,
            url: api.review_url(review_id),
            detail: Box::new(detail),
            state,
        },
        Err(error) => Report::Unreviewed(format!("{error:#}")),
    }
}

/// The first sentence of model text, on one line.
fn first_sentence(text: &str) -> String {
    let line = one_line(text);
    line.split_inclusive(". ")
        .next()
        .unwrap_or_default()
        .trim_end()
        .to_owned()
}

fn print_findings(findings: &[Finding]) {
    for finding in findings {
        say(&format!(
            "    {:<8} {}  {}",
            one_line(&finding.severity),
            location(finding).first().map_or("", String::as_str),
            first_sentence(&finding.claim)
        ));
    }
}

/// The `Code-only:` line. "no findings" appears only in a complete review.
fn code_line(code: &CodeAssessment, complete: bool) -> String {
    match outcome::code_gap(code) {
        Some(reasons) => format!(
            "  Code-only: {} (incomplete: {})",
            code.status.as_str(),
            one_line(&reasons.join(", "))
        ),
        None if code.findings.is_empty() && !complete => "  Code-only: COMPLETED".to_owned(),
        None if code.findings.is_empty() => "  Code-only: COMPLETED, no findings".to_owned(),
        None => format!("  Code-only: COMPLETED, {} findings", code.findings.len()),
    }
}

/// One environment assessment's line. One finished environment says nothing
/// about a review that is still running, failed or lacks an assessment, so
/// "no findings" appears only in a complete review.
fn assessment_line(assessment: &Assessment, complete: bool) -> String {
    let name = format!(
        "Environment check {}",
        one_line(&assessment.environment_display_name)
    );
    match outcome::gap(assessment) {
        Some(reasons) => format!(
            "  {name}: {} (incomplete: {})",
            one_line(&assessment.status),
            one_line(&reasons.join(", "))
        ),
        None if assessment.findings.is_empty() && !complete => format!("  {name}: COMPLETED"),
        None if assessment.findings.is_empty() => format!("  {name}: COMPLETED, no findings"),
        None => format!(
            "  {name}: COMPLETED, {} findings",
            assessment.findings.len()
        ),
    }
}

/// Prints a read review: its status, its CODE result and each environment,
/// each followed by its findings.
fn print_read(
    label: &str,
    review_id: Uuid,
    url: &Url,
    detail: &ReviewDetail,
    state: Option<Outcome>,
    complete: bool,
) {
    match state {
        None => say(&format!(
            "Review of {label} was still running when last read: {url}. Read it later with `proofline findings --review {review_id}`."
        )),
        Some(state) => say(&format!(
            "Proofline reviewed {label}: {} {url}",
            state.as_str()
        )),
    }
    if let Some(code) = outcome::code_assessment(detail) {
        say(&code_line(code, complete));
        print_findings(&code.findings);
    } else if outcome::code_unavailable(detail) {
        say("  Code-only: incomplete (CODE_ASSESSMENT_UNAVAILABLE)");
    }
    for assessment in &detail.assessments {
        say(&assessment_line(assessment, complete));
        print_findings(&assessment.findings);
    }
}

/// Why the hook refuses: `block` refuses a finding at or above `failOn`, and
/// `onIncomplete=block` refuses anything short of a complete review.
fn blocking_reasons(settings: &Settings, failing: bool, gap: bool) -> Vec<String> {
    let mut reasons = Vec::new();
    if settings.mode == Mode::Block && failing {
        reasons.push(format!(
            "a finding at or above {}",
            settings.fail_on.as_str()
        ));
    }
    if settings.on_incomplete == Mode::Block && gap {
        reasons.push("no complete review".to_owned());
    }
    reasons
}

/// Prints each report and applies the exit policy of [`blocking_reasons`].
/// A skipped branch, an unreviewed subject and a review short of complete are
/// each a gap. No answer from a model sets the exit code.
fn conclude(
    hook: Hook,
    settings: &Settings,
    reports: &[(String, Report)],
    skipped: usize,
) -> Verdict {
    let action = hook.action();
    let mut gap = skipped > 0;
    let mut failing = false;
    for (label, report) in reports {
        match report {
            Report::Nothing => say(&format!("Proofline: nothing to review in {label}.")),
            Report::Unreviewed(reason) => {
                gap = true;
                say(&format!(
                    "Proofline could not review {label}: {}",
                    one_line(reason)
                ));
            }
            Report::Read {
                review_id,
                url,
                detail,
                state,
            } => {
                let complete = *state == Some(Outcome::Completed);
                gap |= !complete;
                print_read(label, *review_id, url, detail, *state, complete);
                // A hook's review has no finding decisions, so its unresolved
                // findings decide, whether or not the review is complete.
                failing |= outcome::findings_reach(detail, settings.fail_on);
            }
        }
    }
    if skipped > 0 {
        say(&format!(
            "Proofline reviews at most {MAX_PUSH_REFS} branches per push, so {skipped} more were not reviewed."
        ));
    }
    let reasons = blocking_reasons(settings, failing, gap);
    if !reasons.is_empty() {
        say(&format!(
            "Proofline blocked this {action}: {}. Bypass it once with `git {action} --no-verify`.",
            reasons.join(" and ")
        ));
        return Verdict::Blocked;
    }
    if gap {
        say(&format!("The {action} proceeds without a complete review."));
    }
    Verdict::Done
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    fn finding(severity: &str, lifecycle_state: &str) -> Value {
        json!({
            "id": Uuid::nil(),
            "finding_fingerprint": null,
            "severity": severity,
            "risk_domain": "network",
            "claim": "The port is open.",
            "impact": "Anyone can connect.",
            "lifecycle_state": lifecycle_state,
            "remediation": null,
            "evidence_refs": [],
        })
    }

    fn code(status: &str, incompleteness_kind: Option<&str>, findings: &[Value]) -> Value {
        json!({
            "id": Uuid::nil(),
            "status": status,
            "base_commit_sha": "a".repeat(40),
            "head_commit_sha": "b".repeat(40),
            "findings": findings,
            "incompleteness_kind": incompleteness_kind,
        })
    }

    /// An environment assessment; `reason_codes` empty is a complete one.
    fn environment(status: &str, reason_codes: &[&str], findings: &[Value]) -> Value {
        json!({
            "id": Uuid::nil(),
            "environment_display_name": "production",
            "status": status,
            "findings": findings,
            "checks": {"receipt_recorded": true, "status": "READY", "families": []},
            "incompleteness_kind": null,
            "reason_codes": reason_codes,
            "release_evidence_gap": null,
        })
    }

    fn review(code: Option<Value>, environments: &[Value]) -> ReviewDetail {
        serde_json::from_value(json!({
            "id": Uuid::nil(),
            "kind": "PATCH",
            "status": "COMPLETED",
            "assessment_count": environments.len(),
            "assessments": environments,
            "code_assessment": code,
            "base_commit_sha": null,
            "head_commit_sha": null,
            "open_items": null,
            "pull_request_number": null,
            "repository_full_name": null,
            "run_number": null,
        }))
        .unwrap()
    }

    fn settings(mode: Mode, fail_on: Severity, on_incomplete: Mode) -> Settings {
        Settings {
            mode,
            fail_on,
            on_incomplete,
            timeout: Duration::from_secs(60),
        }
    }

    #[test]
    fn a_mixed_review_labels_the_environment_check_apart_from_the_code_lane() {
        let detail = review(
            Some(code("COMPLETED", Some("TIME_BUDGET_EXHAUSTED"), &[])),
            &[environment("COMPLETED", &[], &[finding("SERIOUS", "OPEN")])],
        );
        let lane = outcome::code_assessment(&detail).unwrap();
        assert_eq!(
            code_line(lane, true),
            "  Code-only: COMPLETED (incomplete: TIME_BUDGET_EXHAUSTED)"
        );
        assert_eq!(
            assessment_line(&detail.assessments[0], true),
            "  Environment check production: COMPLETED, 1 findings"
        );
        let gap = review(
            None,
            &[environment("INCOMPLETE", &["WORLD_UNAVAILABLE"], &[])],
        );
        assert_eq!(
            assessment_line(&gap.assessments[0], false),
            "  Environment check production: INCOMPLETE (incomplete: WORLD_UNAVAILABLE)"
        );
    }

    #[test]
    fn an_open_code_finding_reaches_fail_on_even_when_the_code_lane_is_partial() {
        let open = review(
            Some(code("COMPLETED", None, &[finding("SERIOUS", "OPEN")])),
            &[],
        );
        assert!(outcome::findings_reach(&open, Severity::Serious));
        let warning = review(
            Some(code("COMPLETED", None, &[finding("WARNING", "OPEN")])),
            &[],
        );
        assert!(!outcome::findings_reach(&warning, Severity::Serious));
        let resolved = review(
            Some(code("COMPLETED", None, &[finding("SERIOUS", "RESOLVED")])),
            &[],
        );
        assert!(!outcome::findings_reach(&resolved, Severity::Warning));
        let partial = review(
            Some(code(
                "COMPLETED",
                Some("TIME_BUDGET_EXHAUSTED"),
                &[finding("SERIOUS", "OPEN")],
            )),
            &[],
        );
        assert!(outcome::findings_reach(&partial, Severity::Serious));
        let partial_resolved = review(
            Some(code(
                "COMPLETED",
                Some("TIME_BUDGET_EXHAUSTED"),
                &[finding("SERIOUS", "RESOLVED")],
            )),
            &[],
        );
        assert!(!outcome::findings_reach(
            &partial_resolved,
            Severity::Warning
        ));
    }

    #[test]
    fn an_open_environment_finding_reaches_fail_on_in_any_review() {
        let detail = review(
            None,
            &[environment(
                "INCOMPLETE",
                &["SNAPSHOT_STALE"],
                &[finding("SERIOUS", "OPEN")],
            )],
        );
        assert!(outcome::findings_reach(&detail, Severity::Serious));
        let warning = review(
            None,
            &[environment("COMPLETED", &[], &[finding("WARNING", "OPEN")])],
        );
        assert!(!outcome::findings_reach(&warning, Severity::Serious));
        let resolved = review(
            None,
            &[environment(
                "COMPLETED",
                &[],
                &[finding("SERIOUS", "RESOLVED")],
            )],
        );
        assert!(!outcome::findings_reach(&resolved, Severity::Warning));
    }

    #[test]
    fn warn_mode_never_blocks_a_finding() {
        let warn = settings(Mode::Warn, Severity::Warning, Mode::Warn);
        assert!(blocking_reasons(&warn, true, false).is_empty());
    }

    #[test]
    fn block_mode_blocks_a_finding_at_or_above_fail_on() {
        let block = settings(Mode::Block, Severity::Serious, Mode::Warn);
        assert!(!blocking_reasons(&block, true, true).is_empty());
        assert!(blocking_reasons(&block, false, true).is_empty());
    }

    #[test]
    fn on_incomplete_block_blocks_a_gap() {
        let block = settings(Mode::Warn, Severity::Serious, Mode::Block);
        assert!(!blocking_reasons(&block, true, true).is_empty());
        assert!(blocking_reasons(&block, true, false).is_empty());
    }

    #[test]
    fn skipped_branches_leave_a_push_without_a_complete_review() {
        let block = settings(Mode::Warn, Severity::Serious, Mode::Block);
        assert_eq!(conclude(Hook::PrePush, &block, &[], 1), Verdict::Blocked);
        let warn = settings(Mode::Warn, Severity::Serious, Mode::Warn);
        assert_eq!(conclude(Hook::PrePush, &warn, &[], 1), Verdict::Done);
    }

    #[test]
    fn a_push_reads_git_lines_then_pre_commit_and_never_waits_on_a_terminal() {
        let (a, b, zero) = ("a".repeat(40), "b".repeat(40), "0".repeat(40));
        let lines = format!("refs/heads/main {b} refs/heads/main {a}\n");
        let main = |remote_sha: &str| PushedRef {
            remote_ref: "refs/heads/main".to_owned(),
            local_sha: b.clone(),
            remote_sha: remote_sha.to_owned(),
        };
        let pre_commit = PreCommitPush {
            from_ref: Some(a.clone()),
            to_ref: Some(b.clone()),
            remote_branch: Some("refs/heads/main".to_owned()),
            ..PreCommitPush::default()
        };
        // Git's own lines name every branch, so they win when a manager passes them.
        assert_eq!(
            push_input(Some(&lines), Some(&PreCommitPush::default())).unwrap(),
            PushInput::Refs(vec![main(&a)])
        );
        assert_eq!(
            push_input(Some(""), Some(&pre_commit)).unwrap(),
            PushInput::Refs(vec![main(&a)])
        );
        assert_eq!(
            push_input(None, Some(&pre_commit)).unwrap(),
            PushInput::Refs(vec![main(&a)])
        );
        // prek names the pushed commit of a push from a root commit, pre-commit
        // only the branches.
        let prek_root = PreCommitPush {
            from_ref: None,
            ..pre_commit
        };
        assert_eq!(
            push_input(Some(""), Some(&prek_root)).unwrap(),
            PushInput::Refs(vec![main(&zero)])
        );
        let root = PreCommitPush {
            local_branch: Some("refs/heads/main".to_owned()),
            remote_branch: Some("refs/heads/main".to_owned()),
            ..PreCommitPush::default()
        };
        assert_eq!(
            push_input(Some(""), Some(&root)).unwrap(),
            PushInput::Refs(vec![PushedRef {
                remote_ref: "refs/heads/main".to_owned(),
                local_sha: "refs/heads/main".to_owned(),
                remote_sha: zero,
            }])
        );
        // A tag named first hides any branch pushed with it.
        let tag = PreCommitPush {
            remote_branch: Some("refs/tags/v1".to_owned()),
            ..prek_root
        };
        assert!(matches!(
            push_input(Some(""), Some(&tag)).unwrap(),
            PushInput::Hidden(reason) if reason.contains("only a tag")
        ));
        // pre-commit run by hand, or at another stage, names no push.
        assert!(matches!(
            push_input(Some(""), Some(&PreCommitPush::default())).unwrap(),
            PushInput::Hidden(reason) if reason.contains("stages: [pre-push]")
        ));
        // lefthook without use_stdin leaves the developer's terminal as input.
        assert!(matches!(
            push_input(None, None).unwrap(),
            PushInput::Hidden(reason) if reason.contains("use_stdin: true")
        ));
        // Git runs the hook with no lines when the remote already has everything.
        assert_eq!(
            push_input(Some(""), None).unwrap(),
            PushInput::Refs(Vec::new())
        );
    }

    #[test]
    fn a_push_reviews_created_and_updated_branches_only() {
        let zero = "0".repeat(40);
        let (a, b) = ("a".repeat(40), "b".repeat(40));
        let input = format!(
            "refs/heads/new {a} refs/heads/new {zero}\n\
             refs/heads/main {b} refs/heads/main {a}\n\
             (delete) {zero} refs/heads/old {b}\n\
             (delete) {zero} refs/tags/v0 {b}\n\
             refs/tags/v1 {a} refs/tags/v1 {zero}\n\
             refs/tags/v1 {b} refs/tags/v1 {a}\n\
             HEAD {a} refs/tags/v2 {zero}\n\
             refs/tags/v1 {b} refs/heads/release {zero}\n"
        );
        assert_eq!(
            pushed_refs(&input).unwrap(),
            vec![
                PushedRef {
                    remote_ref: "refs/heads/new".to_owned(),
                    local_sha: a.clone(),
                    remote_sha: zero.clone(),
                },
                PushedRef {
                    remote_ref: "refs/heads/main".to_owned(),
                    local_sha: b.clone(),
                    remote_sha: a,
                },
                PushedRef {
                    remote_ref: "refs/heads/release".to_owned(),
                    local_sha: b,
                    remote_sha: zero,
                },
            ]
        );
        assert!(pushed_refs("refs/heads/main abc\n").is_err());
    }
}
