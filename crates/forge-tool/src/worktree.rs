//! `forge worktree seed [FROM]`: start a git worktree with the dependencies
//! another checkout has already built.
//!
//! What is copied is decided unit by unit, and only units whose reuse Cargo
//! can judge correctly from another directory:
//!
//! * Packages from a registry or a git repository: every source rustc listed
//!   in the unit's dep-info is in Cargo's home (or was generated in the
//!   target directory). Cargo identifies those by version. It compares the
//!   sources of the workspace's own packages and of path dependencies with
//!   the build by modification time, and a worktree checked out before the
//!   other one was built would pass for fresh with different sources. Those
//!   units stay behind, with their fingerprints, and Cargo builds them.
//! * Units that contain no path of the other checkout. Artifacts that
//!   embed one, such as a binary using `env!("OUT_DIR")` or a CMake cache,
//!   stay behind. A build script's own `OUT_DIR` in
//!   what it told Cargo is rewritten, as Cargo itself does.
//!
//! Incremental state, final binaries and documentation are not copied:
//! rustc does not reuse incremental state from another working directory.
//! Files are copy-on-write clones where the filesystem has them, and keep
//! their modification times, which Cargo compares with each other.

use std::collections::HashMap;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::front;
use crate::store::{self, Method};

const USAGE: &str = "usage: forge worktree seed [FROM] [--force]\n\n\
    Clones the dependencies built in another checkout of this repository\n\
    (default: the main worktree) into this worktree's target directory.\n\n\
    \x20 --force   replace an existing target directory";

pub fn cmd(args: &[String]) -> i32 {
    let (mut force, mut from) = (false, None);
    match args.split_first() {
        Some((cmd, rest)) if cmd == "seed" => {
            for a in rest {
                match a.as_str() {
                    "--force" | "-f" => force = true,
                    "-h" | "--help" => {
                        println!("{USAGE}");
                        return 0;
                    }
                    _ if a.starts_with('-') || from.is_some() => {
                        eprintln!("{USAGE}");
                        return 2;
                    }
                    _ => from = Some(Path::new(a)),
                }
            }
        }
        _ => {
            eprintln!("{USAGE}");
            return 2;
        }
    }
    match seed(from, force) {
        Ok(line) => {
            println!("forge: {line}");
            0
        }
        Err(e) => {
            eprintln!("forge: worktree seed: {e}");
            1
        }
    }
}

type Result<T> = std::result::Result<T, String>;

fn git(dir: &Path, args: &[&str]) -> Result<String> {
    let mut cmd = Command::new("git");
    // Inside a hook these name the repository that runs it.
    for var in ["GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_PREFIX", "GIT_OBJECT_DIRECTORY"] {
        cmd.env_remove(var);
    }
    let out = cmd.arg("-C").arg(dir).args(args).stdin(Stdio::null()).output().map_err(|e| format!("cannot run git: {e}"))?;
    if !out.status.success() {
        return Err(format!("git {}: {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim()));
    }
    String::from_utf8(out.stdout).map(|s| s.trim_end().to_string()).map_err(|_| "git printed a path that is not Unicode".into())
}

fn toplevel(dir: &Path) -> Result<PathBuf> {
    let top = PathBuf::from(git(dir, &["rev-parse", "--show-toplevel"])?);
    top.canonicalize().map_err(|e| format!("{}: {e}", top.display()))
}

/// The main worktree comes first in git's list.
fn main_worktree(porcelain: &str) -> Option<&str> {
    let first = porcelain.split("\n\n").next()?;
    if first.lines().any(|l| l == "bare") {
        return None;
    }
    first.lines().find_map(|l| l.strip_prefix("worktree "))
}

fn same_repository(a: &Path, b: &Path) -> bool {
    let common = |dir| git(dir, &["rev-parse", "--git-common-dir"]).ok().and_then(|p| dir.join(p).canonicalize().ok());
    let roots = |dir| git(dir, &["rev-list", "--max-parents=0", "HEAD"]).ok();
    common(a).is_some_and(|dir| Some(dir) == common(b))
        || matches!((roots(a), roots(b)), (Some(a), Some(b)) if a.lines().any(|root| b.lines().any(|r| r == root)))
}

fn seed(from: Option<&Path>, force: bool) -> Result<String> {
    let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
    let here = toplevel(&cwd)?;
    let source = seed_source(&here, from)?;
    default_target(&cwd)?;
    let workspace = workspace_root(&front::proxy("cargo"), &cwd, &here).unwrap_or_else(|| here.clone());
    seed_target(&here, &workspace, &source, from, force)
}

pub(super) fn auto_seed(cwd: &Path, cargo: &Path) -> Result<String> {
    // Avoid running git and cargo again on ordinary warm builds. Only
    // Cargo's workspace answer below is used to choose where to write.
    if let Some(root) = front::workspace_root(cwd) {
        check_destination(&root.join("target"), false)?;
    }
    default_target(cwd)?;
    let here = toplevel(cwd)?;
    let source = seed_source(&here, None)?;
    let workspace = workspace_root(cargo, cwd, &here).ok_or("no Cargo workspace found in this worktree")?;
    seed_target(&here, &workspace, &source, None, false)
}

fn seed_source(here: &Path, from: Option<&Path>) -> Result<PathBuf> {
    let source = match from {
        Some(dir) => toplevel(dir)?,
        None => {
            let list = git(here, &["worktree", "list", "--porcelain"])?;
            let main = main_worktree(&list).ok_or("the main worktree is bare: name a checkout to seed from")?;
            toplevel(Path::new(main))?
        }
    };
    if source == here {
        return Err(match from {
            Some(_) => "FROM is this worktree".into(),
            None => "this is the main worktree: name the checkout to seed from".into(),
        });
    }
    if !same_repository(here, &source) {
        return Err(format!("{} is not a checkout of this repository", source.display()));
    }
    Ok(source)
}

fn default_target(cwd: &Path) -> Result<()> {
    for var in ["CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR", "CARGO_BUILD_BUILD_DIR"] {
        if std::env::var_os(var).is_some_and(|v| !v.is_empty()) {
            return Err(format!("{var} is set: builds here do not use the worktree's own target directory"));
        }
    }
    if front::cargo_config_mentions_from(cwd, &["target-dir", "build-dir"]) {
        return Err("a cargo config sets the target directory: builds here may not use the worktree's own".into());
    }
    Ok(())
}

fn check_destination(dest: &Path, force: bool) -> Result<()> {
    // A linked target directory belongs to others too.
    match fs::symlink_metadata(dest) {
        Ok(md) if md.is_symlink() => {
            return Err(format!("{} is a symbolic link: left as it is (remove the link to seed a target directory of its own)", dest.display()));
        }
        Ok(md) if !md.is_dir() => return Err(format!("{} is not a directory", dest.display())),
        Ok(_) if !force && fs::read_dir(dest).map_err(|e| format!("{}: {e}", dest.display()))?.next().is_some() => {
            return Err(format!("{} is not empty: pass --force to replace it", dest.display()));
        }
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("{}: {e}", dest.display())),
    }
    Ok(())
}

fn seed_target(here: &Path, workspace: &Path, source: &Path, from: Option<&Path>, force: bool) -> Result<String> {
    let relative = workspace.strip_prefix(here).unwrap_or(Path::new(""));
    let source_target = source.join(relative).join("target");
    let dest = workspace.join("target");
    check_destination(&dest, force)?;
    let real = source_target.canonicalize().map_err(|_| format!("nothing to seed from: {} does not exist", source_target.display()))?;
    if dest.canonicalize().is_ok_and(|dest| dest == real || dest.starts_with(&real) || real.starts_with(&dest)) {
        return Err(format!("{} is already the target directory of {}", dest.display(), source.display()));
    }

    let _source_locks = lock(&real, false)?;
    let _dest_locks = lock(&dest, true)?;
    // The ways the other checkout's paths can be spelled in its outputs.
    let mut paths = vec![source.to_owned(), source.join(relative), source_target.clone(), real.clone()];
    if let Some(dir) = from {
        paths.extend(std::path::absolute(dir));
    }
    if let Ok(list) = git(here, &["worktree", "list", "--porcelain"]) {
        // As git, and so a shell, spells it.
        paths.extend(
            list.lines()
                .filter_map(|l| l.strip_prefix("worktree "))
                .map(PathBuf::from)
                .filter(|p| p.canonicalize().is_ok_and(|p| p == source)),
        );
    }
    let mut foreign: Vec<Vec<u8>> = paths.iter().map(|p| p.as_os_str().as_encoded_bytes().to_vec()).collect();
    foreign.sort();
    foreign.dedup();

    let units: Vec<Unit> = profiles(&real).iter().flat_map(|profile| units(profile)).collect();
    let cargo_home = cargo_homes();
    let states: Vec<State> = units.iter().map(|u| u.state(&real, &cargo_home)).collect();
    // A build script's run says nothing about where its package is from:
    // the script's own compilation does.
    let (mut pinned, mut local): (HashMap<&str, bool>, HashMap<&str, bool>) = Default::default();
    for (u, s) in units.iter().zip(&states) {
        match s {
            State::Pinned if u.kind == UnitKind::BuildScript => drop(pinned.insert(&u.package, true)),
            State::Local => drop(local.insert(&u.package, true)),
            _ => {}
        }
    }
    let keep: Vec<&Unit> = units
        .iter()
        .zip(&states)
        .filter(|(u, s)| !local.contains_key(u.package.as_str()) && (**s == State::Pinned || (**s == State::Run && pinned.contains_key(u.package.as_str()))))
        .map(|(u, _)| u)
        .filter(|u| u.relocatable(&foreign))
        .collect();
    if keep.is_empty() {
        return Err(format!("{} has no dependency that can be reused", source_target.display()));
    }

    // Another machine or container can have this process id in the same
    // directory. Only a directory made here is removed below.
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let staging = workspace.join(format!(".forge-seed-{}-{nanos}", std::process::id()));
    fs::create_dir(&staging).map_err(|e| format!("cannot create {}: {e}", staging.display()))?;
    let mut total = Copied::default();
    let result = (|| -> io::Result<()> {
        for unit in &keep {
            for piece in &unit.pieces {
                let Ok(rel) = piece.strip_prefix(&real) else { continue };
                copy(piece, &staging.join(rel), &mut total)?;
            }
            unit.rewrite(&real, &staging, &foreign, &dest)?;
        }
        // Cargo's mark of a target directory, which the wrapper looks for.
        let tag = "Signature: 8a477f597d28d172789f06886806bc55\n# This file is a cache directory tag created by cargo.\n# For information about cache directory tags see https://bford.info/cachedir/\n";
        fs::write(staging.join("CACHEDIR.TAG"), tag)?;
        publish(&staging, &dest, force)
    })();
    if let Err(e) = result {
        let _ = fs::remove_dir_all(&staging);
        return Err(format!("cannot seed {}: {e}", dest.display()));
    }
    let how = if total.copied == 0 { "cloned, no extra disk" } else { "copied" };
    Ok(format!(
        "seeded {} of {} units from {} ({} {how}); cargo builds the others (this repository's crates, and what names the other checkout)",
        keep.len(),
        units.len(),
        source.display(),
        store::human(total.bytes)
    ))
}

/// Puts the finished directory in place. Only `--force` replaces files, and
/// then the old ones are removed once the new ones are there.
fn publish(staging: &Path, dest: &Path, force: bool) -> io::Result<()> {
    if !force {
        // Neither step succeeds if a build started here in the meantime.
        return match fs::remove_dir(dest) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
            _ => fs::rename(staging, dest),
        };
    }
    let old = staging.with_extension("old");
    match fs::rename(dest, &old) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => return fs::rename(staging, dest),
        Err(e) => return Err(e),
    }
    if let Err(e) = fs::rename(staging, dest) {
        let _ = fs::rename(&old, dest);
        return Err(e);
    }
    let _ = fs::remove_dir_all(old);
    Ok(())
}

/// The workspace `cwd` is in, if it belongs to this worktree.
fn workspace_root(cargo: &Path, cwd: &Path, top: &Path) -> Option<PathBuf> {
    let out = Command::new(cargo)
        .args(["locate-project", "--workspace", "--message-format", "plain"])
        .current_dir(cwd)
        .stderr(Stdio::null())
        .output();
    out.ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|manifest| Path::new(manifest.trim_end()).parent()?.canonicalize().ok())
        .filter(|root| root.starts_with(top))
}

fn cargo_homes() -> Vec<PathBuf> {
    let home = std::env::var_os("CARGO_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::home_dir().map(|h| h.join(".cargo")))
        .unwrap_or_default();
    let mut homes = vec![home.clone()];
    homes.extend(home.canonicalize());
    homes.iter().flat_map(|h| [h.join("registry/src"), h.join("git/checkouts")]).collect()
}

/// Cargo's locks of every profile: no build runs while its files are copied
/// or replaced. A build that has only begun has its lock and nothing else that
/// tells a profile, so every directory one could be in is asked.
fn lock(target: &Path, exclusive: bool) -> Result<Vec<File>> {
    let mut held = Vec::new();
    let below = |dirs: &[PathBuf]| dirs.iter().flat_map(|dir| children(dir)).filter(|d| real_dir(d)).collect::<Vec<_>>();
    let top = vec![target.to_owned()];
    let profiles = below(&top);
    let of_triples = below(&profiles);
    for dir in [top, profiles, of_triples].concat() {
        for name in [".cargo-lock", ".cargo-build-lock", ".cargo-artifact-lock"] {
            let Ok(file) = File::options().read(true).write(exclusive).open(dir.join(name)) else { continue };
            let locked = if exclusive { file.try_lock() } else { file.try_lock_shared() };
            match locked {
                Ok(()) => held.push(file),
                Err(fs::TryLockError::WouldBlock) => return Err(format!("a build is running in {}: try again when it is done", target.display())),
                // Cargo does without locks on such a filesystem too.
                Err(fs::TryLockError::Error(_)) => {}
            }
        }
    }
    Ok(held)
}

fn children(dir: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<_> = fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).collect();
    paths.sort();
    paths
}

fn real_dir(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|md| md.is_dir())
}

/// `target/<profile>` and `target/<triple>/<profile>`.
fn profiles(target: &Path) -> Vec<PathBuf> {
    let is_profile = |dir: &PathBuf| real_dir(&dir.join("build")) || real_dir(&dir.join(".fingerprint"));
    let mut found = Vec::new();
    for dir in children(target).into_iter().filter(|d| real_dir(d)) {
        if is_profile(&dir) {
            found.push(dir);
        } else {
            found.extend(children(&dir).into_iter().filter(|d| real_dir(d) && is_profile(d)));
        }
    }
    found
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnitKind {
    Run,
    BuildScript,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Compiled from sources that a registry or a git revision pins.
    Pinned,
    /// The run of a build script.
    Run,
    /// Compiled from anything else.
    Local,
    /// Not finished, or not understood.
    Unknown,
}

struct Unit {
    package: String,
    kind: UnitKind,
    /// The files and directories this unit owns.
    pieces: Vec<PathBuf>,
    /// What the build script printed, and where it was told to write.
    run: Option<[PathBuf; 2]>,
}

fn hash_suffix(name: &str) -> Option<(&str, &str)> {
    let (stem, hash) = name.rsplit_once('-')?;
    (hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then_some((stem, hash))
}

fn unit(package: &str, fingerprint: &Path, pieces: Vec<PathBuf>) -> Option<Unit> {
    let names: Vec<String> = children(fingerprint).iter().filter_map(|p| Some(p.file_name()?.to_str()?.to_string())).collect();
    let record = names.iter().find(|n| n.ends_with(".json"))?.strip_suffix(".json")?;
    // Cargo empties the record of a unit it is about to build.
    if fs::metadata(fingerprint.join(record)).map_or(0, |md| md.len()) == 0 {
        return None;
    }
    let kind = match record {
        _ if record.starts_with("run-build-script-") => UnitKind::Run,
        _ if record.starts_with("build-script-") => UnitKind::BuildScript,
        _ => UnitKind::Other,
    };
    Some(Unit { package: package.to_string(), kind, pieces, run: None })
}

/// The finished units of a profile, in either of Cargo's layouts:
/// `build/<package>/<hash>/{fingerprint,out,run}`, or
/// `.fingerprint/<package>-<hash>`, `build/<package>-<hash>` and
/// `deps/*-<hash>.*`.
fn units(profile: &Path) -> Vec<Unit> {
    let mut found = Vec::new();
    let build = Some(profile.join("build")).filter(|d| real_dir(d));
    for package in build.iter().flat_map(|d| children(d)).filter(|d| real_dir(d)) {
        let Some(name) = package.file_name().and_then(OsStr::to_str) else { continue };
        for dir in children(&package).into_iter().filter(|d| real_dir(&d.join("fingerprint"))) {
            if let Some(mut u) = unit(name, &dir.join("fingerprint"), vec![dir.clone()]) {
                u.run = (u.kind == UnitKind::Run).then(|| [dir.join("run/stdout"), dir.join("run/root-output")]);
                found.push(u);
            }
        }
    }
    let mut deps: HashMap<String, Vec<PathBuf>> = HashMap::new();
    // A directory reached through a link could be anywhere: only what is
    // really below the target directory is a unit's.
    for dir in [profile.join("deps"), profile.join("deps/.forge-ids")].into_iter().filter(|d| real_dir(d)) {
        for file in children(&dir) {
            let name = file.file_name().and_then(OsStr::to_str).unwrap_or("");
            if let Some((_, hash)) = hash_suffix(name.split('.').next().unwrap_or("")) {
                deps.entry(hash.to_string()).or_default().push(file);
            }
        }
    }
    let fingerprints = Some(profile.join(".fingerprint")).filter(|d| real_dir(d));
    for fingerprint in fingerprints.iter().flat_map(|d| children(d)) {
        let Some((name, hash)) = fingerprint.file_name().and_then(OsStr::to_str).and_then(hash_suffix) else { continue };
        let mut pieces = vec![fingerprint.clone()];
        let build = profile.join("build").join(format!("{name}-{hash}"));
        if real_dir(&build) {
            pieces.push(build.clone());
        }
        pieces.extend(deps.remove(hash).unwrap_or_default());
        if let Some(mut u) = unit(name, &fingerprint, pieces) {
            u.run = (u.kind == UnitKind::Run).then(|| [build.join("output"), build.join("root-output")]);
            found.push(u);
        }
    }
    found
}

/// Every file below `path`. `None` when there is something a copy cannot
/// reproduce, such as a link out of its directory.
fn files(path: &Path, out: &mut Vec<PathBuf>) -> Option<()> {
    let md = fs::symlink_metadata(path).ok()?;
    if md.is_dir() {
        for entry in fs::read_dir(path).ok()? {
            files(&entry.ok()?.path(), out)?;
        }
    } else if md.is_symlink() {
        sibling_link(path)?;
    } else if md.is_file() {
        out.push(path.to_owned());
    } else {
        return None;
    }
    Some(())
}

/// The target of a link to a file or directory beside it.
fn sibling_link(path: &Path) -> Option<PathBuf> {
    let target = fs::read_link(path).ok()?;
    let mut parts = target.components();
    (matches!(parts.next(), Some(Component::Normal(_))) && parts.next().is_none()).then_some(target)
}

fn is_dep_info(path: &Path) -> bool {
    path.extension() == Some(OsStr::new("d"))
}

impl Unit {
    fn files(&self) -> Option<Vec<PathBuf>> {
        let mut found = Vec::new();
        for piece in &self.pieces {
            files(piece, &mut found)?;
        }
        Some(found)
    }

    fn state(&self, target: &Path, cargo_home: &[PathBuf]) -> State {
        if self.kind == UnitKind::Run {
            return State::Run;
        }
        let Some(files) = self.files() else { return State::Unknown };
        let mut pinned = false;
        for file in files.iter().filter(|f| is_dep_info(f)) {
            let Ok(text) = fs::read_to_string(file) else { return State::Unknown };
            // rustc adds an empty rule for every source.
            for source in text.lines().filter(|l| !l.starts_with('#')).filter_map(|l| l.strip_suffix(':')) {
                let source = crate::normalized_path(Path::new(&source.replace("\\ ", " ")));
                if cargo_home.iter().any(|home| source.starts_with(home)) {
                    pinned = true;
                } else if !(source.starts_with(target) || source.canonicalize().is_ok_and(|s| s.starts_with(target))) {
                    return State::Local;
                }
            }
        }
        if pinned { State::Pinned } else { State::Unknown }
    }

    /// Does nothing in this unit name the other checkout? Cargo reads a
    /// compilation's dep-info once. A script's output names its own
    /// `OUT_DIR`, and a compiled script is only run where it is fresh.
    fn relocatable(&self, foreign: &[Vec<u8>]) -> bool {
        let mentions = |bytes: &[u8]| foreign.iter().any(|path| memchr::memmem::find(bytes, path).is_some());
        let Some(files) = self.files() else { return false };
        // Debug information can hold a path in two parts. The end of it, with
        // the unit's hash, stays in one.
        let mut tail = None;
        if let Some([stdout, root]) = &self.run {
            let (Ok(text), Ok(out_dir)) = (fs::read_to_string(stdout), fs::read_to_string(root)) else { return false };
            if out_dir.is_empty() || mentions(text.replace(&out_dir, "").as_bytes()) {
                return false;
            }
            tail = Path::new(&out_dir).parent().and_then(Path::file_name).and_then(OsStr::to_str).map(|hash| format!("{hash}/out/"));
        }
        let mentions = |bytes: &[u8]| mentions(bytes) || tail.as_ref().is_some_and(|t| memchr::memmem::find(bytes, t.as_bytes()).is_some());
        files.iter().all(|file| {
            let own = self.run.as_ref().is_some_and(|run| run.contains(file));
            let script = self.kind == UnitKind::BuildScript && file.file_stem().and_then(OsStr::to_str).is_some_and(|n| n.starts_with("build_script_") || n.starts_with("build-script-"));
            own || script || is_dep_info(file) || fs::read(file).is_ok_and(|bytes| !mentions(&bytes))
        })
    }

    /// Gives the copies of dep-info and of a script's output the paths of
    /// this worktree.
    fn rewrite(&self, target: &Path, staging: &Path, foreign: &[Vec<u8>], dest: &Path) -> io::Result<()> {
        let Some(dest) = dest.to_str() else { return Err(io::Error::other("the path is not Unicode")) };
        let moved = |path: &Path| path.strip_prefix(target).ok().map(|rel| staging.join(rel));
        let replace = |path: &Path, from: &str, to: &str| -> io::Result<()> {
            let text = fs::read_to_string(path)?;
            if text.contains(from) {
                rewrite_file(path, text.replace(from, to).as_bytes())?;
            }
            Ok(())
        };
        if let Some([stdout, root]) = &self.run {
            let old = fs::read_to_string(root)?;
            let out = root.parent().and_then(Path::parent).filter(|_| root.parent().is_some_and(|p| p.ends_with("run")));
            let out = out.or(root.parent()).unwrap_or(target).join("out");
            let new = Path::new(dest).join(out.strip_prefix(target).map_err(io::Error::other)?);
            for file in [stdout, root].into_iter().filter_map(|f| moved(f)) {
                replace(&file, &old, &new.to_string_lossy())?;
            }
        }
        // Longest first: the target directory is below the checkout.
        for file in self.files().unwrap_or_default().iter().filter(|f| is_dep_info(f)) {
            let Some(file) = moved(file) else { continue };
            for path in foreign.iter().rev().filter_map(|p| std::str::from_utf8(p).ok()).filter(|p| p.ends_with("/target")) {
                replace(&file, &format!("{path}/"), &format!("{dest}/"))?;
            }
        }
        Ok(())
    }
}

/// Replaces the staged regular file `path` with `data`, keeping its mode and
/// modification time. Never writes through a link: a sibling link copied
/// into the staging directory is refused rather than followed.
fn rewrite_file(path: &Path, data: &[u8]) -> io::Result<()> {
    use std::io::Write;
    let md = fs::symlink_metadata(path)?;
    if !md.is_file() {
        return Err(io::Error::other(format!("{} is not a regular file", path.display())));
    }
    let tmp = store::temp_sibling(path);
    let result = (|| {
        let mut file = File::options().write(true).create_new(true).open(&tmp)?;
        file.write_all(data)?;
        file.set_permissions(md.permissions())?;
        file.set_modified(md.modified()?)?;
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

#[derive(Default)]
struct Copied {
    bytes: u64,
    copied: u64,
}

fn copy(from: &Path, to: &Path, total: &mut Copied) -> io::Result<()> {
    let md = fs::symlink_metadata(from)?;
    if md.is_dir() {
        fs::create_dir_all(to)?;
        for entry in fs::read_dir(from)? {
            let entry = entry?;
            copy(&entry.path(), &to.join(entry.file_name()), total)?;
        }
    } else if md.is_symlink() {
        let target = sibling_link(from).ok_or_else(|| io::Error::other("a link changed while it was copied"))?;
        std::os::unix::fs::symlink(target, to)?;
    } else {
        // A clone keeps the modification time, a copy does not.
        if store::with_parent(to, || store::clone_or_copy(from, to))? == Method::Copy {
            total.copied += md.len();
            File::open(to)?.set_modified(md.modified()?)?;
        }
        total.bytes += md.len();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_main_worktree_is_the_first_one_with_files() {
        let list = "worktree /src/main\nHEAD 1\nbranch refs/heads/main\n\nworktree /src/two words\nHEAD 2\ndetached\n";
        assert_eq!(main_worktree(list), Some("/src/main"));
        assert_eq!(main_worktree("worktree /src/repo.git\nbare\n\nworktree /src/a\nHEAD 1\n"), None);
    }

    #[test]
    fn unit_names_end_in_a_hash() {
        assert_eq!(hash_suffix("libfoo-bar-0123456789abcdef"), Some(("libfoo-bar", "0123456789abcdef")));
        assert_eq!(hash_suffix("foo-bar"), None);
        assert_eq!(hash_suffix("foo-0123456789abcdeg"), None);
    }

    /// A unit of Cargo's layout with a directory per unit.
    fn write_unit(target: &Path, package: &str, hash: &str, record: &str, sources: &[&str], object: &str) {
        let dir = target.join("debug/build").join(package).join(hash);
        fs::create_dir_all(dir.join("fingerprint")).unwrap();
        fs::create_dir_all(dir.join("out")).unwrap();
        fs::write(dir.join("fingerprint").join(record), "0123").unwrap();
        fs::write(dir.join("fingerprint").join(format!("{record}.json")), "{}").unwrap();
        let deps: String = sources.iter().map(|s| format!("{s}:\n")).collect();
        fs::write(dir.join("out/x.d"), format!("{}/x.rlib: a\n\n{deps}# env-dep:OUT_DIR=/x:\n", dir.join("out").display())).unwrap();
        fs::write(dir.join("out/libx.rlib"), object).unwrap();
    }

    #[test]
    fn only_pinned_units_without_paths_can_move() {
        let target = store::test_dir("seed-units").canonicalize().unwrap().join("target");
        let home = [PathBuf::from("/cargo/registry/src")];
        let pinned = "/cargo/registry/src/index/dep-1.0/src/lib.rs";
        let generated = target.join("debug/build/dep/b/out/gen.rs");
        write_unit(&target, "dep", "a", "lib-dep", &[pinned, "/cargo/registry/src/index/dep-1.0/src/x/../data.der", generated.to_str().unwrap()], "code");
        write_unit(&target, "embeds", "a", "lib-embeds", &[pinned], &format!("code {} code", target.display()));
        write_unit(&target, "member", "a", "lib-member", &["src/lib.rs"], "code");
        write_unit(&target, "escapes", "a", "lib-escapes", &["/cargo/registry/src/../../../work/lib.rs"], "code");
        write_unit(&target, "mixed", "a", "lib-mixed", &[pinned, "/elsewhere/lib.rs"], "code");
        write_unit(&target, "empty", "a", "lib-empty", &[], "code");
        write_unit(&target, "unfinished", "a", "lib-unfinished", &[pinned], "code");
        fs::write(target.join("debug/build/unfinished/a/fingerprint/lib-unfinished"), "").unwrap();
        write_unit(&target, "linked", "a", "lib-linked", &[pinned], "code");
        std::os::unix::fs::symlink(&target, target.join("debug/build/linked/a/out/link")).unwrap();
        let foreign = [target.to_str().unwrap().as_bytes().to_vec()];
        let found: HashMap<String, (State, bool)> = profiles(&target)
            .iter()
            .flat_map(|p| units(p))
            .map(|u| (u.package.clone(), (u.state(&target, &home), u.relocatable(&foreign))))
            .collect();
        assert_eq!(found["dep"], (State::Pinned, true));
        assert_eq!(found["embeds"], (State::Pinned, false));
        for package in ["member", "escapes", "mixed"] {
            assert_eq!(found[package].0, State::Local, "{package}");
        }
        for package in ["empty", "linked"] {
            assert_eq!(found[package].0, State::Unknown, "{package}");
        }
        assert!(!found.contains_key("unfinished"));
        fs::remove_dir_all(target.parent().unwrap()).unwrap();
    }

    #[test]
    fn linked_directories_and_staged_links_are_not_followed() {
        let root = store::test_dir("seed-links").canonicalize().unwrap();
        let target = root.join("target");
        let outside = root.join("outside");
        let hash = "0123456789abcdef";
        // A profile whose `deps` and `.fingerprint` lead out of the target.
        fs::create_dir_all(outside.join(format!("dep-{hash}"))).unwrap();
        fs::write(outside.join(format!("dep-{hash}/lib-dep")), "01").unwrap();
        fs::write(outside.join(format!("dep-{hash}/lib-dep.json")), "{}").unwrap();
        fs::write(outside.join(format!("libdep-{hash}.rlib")), "secret").unwrap();
        let profile = target.join("debug");
        fs::create_dir_all(&profile).unwrap();
        std::os::unix::fs::symlink(&outside, profile.join("deps")).unwrap();
        std::os::unix::fs::symlink(&outside, profile.join(".fingerprint")).unwrap();
        std::os::unix::fs::symlink(&outside, profile.join("build")).unwrap();
        assert!(units(&profile).is_empty());

        // Rewriting a staged file never writes through a link.
        let victim = root.join("victim.d");
        fs::write(&victim, "keep").unwrap();
        let staged = root.join("staged.d");
        std::os::unix::fs::symlink(&victim, &staged).unwrap();
        assert!(rewrite_file(&staged, b"changed").is_err());
        assert_eq!(fs::read_to_string(&victim).unwrap(), "keep");
        // A regular file is replaced, keeping its mode and modification time.
        let plain = root.join("plain.d");
        fs::write(&plain, "old").unwrap();
        let stamp = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000);
        File::options().write(true).open(&plain).unwrap().set_modified(stamp).unwrap();
        rewrite_file(&plain, b"new").unwrap();
        assert_eq!(fs::read_to_string(&plain).unwrap(), "new");
        assert_eq!(fs::metadata(&plain).unwrap().modified().unwrap(), stamp);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_older_layout_groups_files_by_hash() {
        let target = store::test_dir("seed-classic").canonicalize().unwrap().join("target");
        let profile = target.join("release");
        let hash = "0123456789abcdef";
        for (file, text) in [
            (format!(".fingerprint/dep-{hash}/lib-dep"), "01"),
            (format!(".fingerprint/dep-{hash}/lib-dep.json"), "{}"),
            (format!("deps/dep-{hash}.d"), "x\n/cargo/registry/src/i/dep/src/lib.rs:\n"),
            (format!("deps/libdep-{hash}.rlib"), "code"),
            (format!("deps/.forge-ids/libdep-{hash}.rlib"), "2"),
            ("deps/libother-fedcba9876543210.rlib".into(), "code"),
        ] {
            let path = profile.join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
        let found = units(&profile);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].pieces.len(), 4);
        assert_eq!(found[0].state(&target, &[PathBuf::from("/cargo/registry/src")]), State::Pinned);
        fs::remove_dir_all(target.parent().unwrap()).unwrap();
    }
}
