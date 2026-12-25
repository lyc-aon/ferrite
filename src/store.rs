//! Ferrite's own files, readable only by their owner.

use anyhow::{Context, Result};
use serde::{Serialize, de::DeserializeOwned};
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

/// Where the file `name` belongs: `~/.config/ferrite`.
pub fn path(name: &str) -> Result<PathBuf> {
    #[cfg(test)]
    let config = std::env::temp_dir().join(format!("ferrite-test-{}", std::process::id()));
    #[cfg(not(test))]
    let config = match std::env::var_os("XDG_CONFIG_HOME").filter(|dir| !dir.is_empty()) {
        Some(dir) => PathBuf::from(dir),
        None => PathBuf::from(std::env::var_os("HOME").context("HOME is not set")?).join(".config"),
    };
    Ok(config.join("ferrite").join(name))
}

/// The folder `name` next to those files, made if need be.
pub fn folder(name: &str) -> Result<PathBuf> {
    let folder = path(name)?;
    make_folder(&folder)?;
    Ok(folder)
}

fn make_folder(folder: &Path) -> Result<()> {
    DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(folder)
        .with_context(|| format!("cannot make {}", folder.display()))
}

/// Reads a JSON file. A missing one gives the default.
pub fn read<T: DeserializeOwned + Default>(path: &Path) -> Result<T> {
    match fs::read(path) {
        Ok(bytes) => {
            serde_json::from_slice(&bytes).with_context(|| format!("{} is damaged", path.display()))
        }
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(T::default()),
        Err(error) => Err(error).with_context(|| format!("cannot read {}", path.display())),
    }
}

/// Replaces a JSON file in one step, so a crash leaves the old or the new one.
pub fn write(path: &Path, value: &impl Serialize) -> Result<()> {
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut file = create(&temporary)?;
    file.write_all(&serde_json::to_vec_pretty(value)?)?;
    file.sync_all()?;
    fs::rename(&temporary, path).with_context(|| format!("cannot write {}", path.display()))
}

/// Waits for exclusive use of `path` among ferrite processes, until the
/// returned file is dropped.
pub fn lock(path: &Path) -> Result<File> {
    let file = create(&path.with_extension("lock"))?;
    file.lock()?;
    Ok(file)
}

fn create(path: &Path) -> Result<File> {
    if let Some(dir) = path.parent() {
        make_folder(dir)?;
    }
    OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)
        .with_context(|| format!("cannot write {}", path.display()))
}
