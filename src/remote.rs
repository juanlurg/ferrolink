//! Reading inputs from and writing outputs to S3.
//!
//! Remote objects are staged through local temporary files: inputs are
//! downloaded before the run and outputs uploaded after it. Credentials and
//! region come from the usual AWS environment (environment variables, ECS
//! task role, EC2 instance profile).

use std::path::PathBuf;

use anyhow::{Context, Result, bail};

/// Maps the paths given on the command line to local files, fetching and
/// publishing remote ones.
pub struct Staging {
    dir: Option<PathBuf>,
    /// `(local file, remote uri)` to upload when the run has finished.
    uploads: Vec<(PathBuf, String)>,
    staged: usize,
}

fn is_remote(path: &str) -> bool {
    path.starts_with("s3://")
}

fn is_data_file(name: &str) -> bool {
    name.ends_with(".parquet") || name.ends_with(".csv")
}

impl Staging {
    pub fn new() -> Staging {
        Staging { dir: None, uploads: Vec::new(), staged: 0 }
    }

    /// A fresh local path whose file name ends like `uri`'s.
    fn local_path(&mut self, uri: &str) -> Result<PathBuf> {
        let dir = match &self.dir {
            Some(dir) => dir.clone(),
            None => {
                let dir = std::env::temp_dir().join(format!("ferrolink-{}", std::process::id()));
                std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
                self.dir.insert(dir).clone()
            }
        };
        self.staged += 1;
        let name = uri.trim_end_matches('/').rsplit('/').next().unwrap_or("object");
        Ok(dir.join(format!("{}-{name}", self.staged)))
    }

    /// Local path of a single input file (settings, model), downloading it if remote.
    pub fn file(&mut self, uri: &str) -> Result<String> {
        if !is_remote(uri) {
            return Ok(uri.to_string());
        }
        let local = self.local_path(uri)?;
        s3::download(uri, &local, false)?;
        Ok(local.to_string_lossy().into_owned())
    }

    /// Local path of a data input, downloading it if remote. A remote URI that
    /// does not name a `.parquet`/`.csv` object is treated as a prefix, and
    /// every such object under it is fetched into one directory.
    pub fn data(&mut self, uri: &str) -> Result<String> {
        if !is_remote(uri) {
            return Ok(uri.to_string());
        }
        let local = self.local_path(uri)?;
        s3::download(uri, &local, !is_data_file(uri))?;
        Ok(local.to_string_lossy().into_owned())
    }

    /// Local path to write an output to; remote outputs are uploaded by `finish`.
    pub fn output(&mut self, uri: &str) -> Result<String> {
        if !is_remote(uri) {
            return Ok(uri.to_string());
        }
        let local = self.local_path(uri)?;
        self.uploads.push((local.clone(), uri.to_string()));
        Ok(local.to_string_lossy().into_owned())
    }

    /// Uploads the remote outputs.
    pub fn finish(&mut self) -> Result<()> {
        for (local, uri) in self.uploads.drain(..) {
            s3::upload(&local, &uri)?;
            crate::log!("uploaded {uri}");
        }
        Ok(())
    }
}

impl Drop for Staging {
    /// Removes the temporary files, whether the run succeeded or not.
    fn drop(&mut self) {
        if let Some(dir) = &self.dir {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

#[cfg(not(feature = "s3"))]
mod s3 {
    use super::*;

    pub fn download(uri: &str, _: &std::path::Path, _: bool) -> Result<()> {
        bail!("{uri}: this build has no S3 support (rebuild with the `s3` feature)")
    }

    pub fn upload(_: &std::path::Path, uri: &str) -> Result<()> {
        bail!("{uri}: this build has no S3 support (rebuild with the `s3` feature)")
    }
}

#[cfg(feature = "s3")]
mod s3 {
    use std::io::Write;
    use std::path::Path;
    use std::sync::Arc;

    use futures_util::{StreamExt, TryStreamExt};
    use object_store::aws::AmazonS3Builder;
    use object_store::buffered::BufWriter;
    use object_store::path::Path as Key;
    use object_store::{ObjectStore, ObjectStoreExt};
    use tokio::io::AsyncWriteExt;

    use super::*;

    fn runtime() -> Result<tokio::runtime::Runtime> {
        Ok(tokio::runtime::Builder::new_current_thread().enable_all().build()?)
    }

    /// Splits `s3://bucket/key` into a client for the bucket and the key.
    fn open(uri: &str) -> Result<(Arc<dyn ObjectStore>, Key)> {
        let rest = uri.strip_prefix("s3://").unwrap_or(uri);
        let (bucket, key) = rest.split_once('/').unwrap_or((rest, ""));
        if bucket.is_empty() {
            bail!("{uri}: missing bucket name");
        }
        let store = AmazonS3Builder::from_env()
            .with_bucket_name(bucket)
            .build()
            .with_context(|| format!("connecting to bucket {bucket}"))?;
        Ok((Arc::new(store), Key::parse(key).with_context(|| format!("{uri}: invalid key"))?))
    }

    async fn fetch(store: &dyn ObjectStore, key: &Key, local: &Path) -> Result<()> {
        let mut stream = store.get(key).await?.into_stream();
        let mut file = std::fs::File::create(local).with_context(|| format!("creating {}", local.display()))?;
        while let Some(chunk) = stream.next().await {
            file.write_all(&chunk?)?;
        }
        Ok(())
    }

    pub fn download(uri: &str, local: &Path, prefix: bool) -> Result<()> {
        let (store, key) = open(uri)?;
        runtime()?.block_on(async {
            if !prefix {
                return fetch(store.as_ref(), &key, local).await.with_context(|| format!("downloading {uri}"));
            }
            let objects: Vec<_> = store.list(Some(&key)).try_collect().await.with_context(|| format!("listing {uri}"))?;
            let mut keys: Vec<Key> =
                objects.into_iter().map(|o| o.location).filter(|k| is_data_file(k.as_ref())).collect();
            keys.sort();
            if keys.is_empty() {
                bail!("{uri}: no .parquet or .csv objects under this prefix");
            }
            std::fs::create_dir_all(local)?;
            // Numbered names keep the objects in key order and avoid clashes.
            let jobs = keys.iter().enumerate().map(|(i, k)| {
                let name = k.filename().unwrap_or("object").to_string();
                let target = local.join(format!("{i:06}-{name}"));
                let store = store.clone();
                async move { fetch(store.as_ref(), k, &target).await.with_context(|| format!("downloading {k}")) }
            });
            futures_util::stream::iter(jobs).buffer_unordered(8).try_collect::<Vec<()>>().await?;
            crate::log!("downloaded {} objects from {uri}", keys.len());
            Ok(())
        })
    }

    pub fn upload(local: &Path, uri: &str) -> Result<()> {
        let (store, key) = open(uri)?;
        runtime()?.block_on(async {
            let mut file = tokio::fs::File::open(local).await?;
            // Buffers small objects into one PUT and switches to multipart for large ones.
            let mut writer = BufWriter::new(store, key);
            tokio::io::copy(&mut file, &mut writer).await?;
            writer.shutdown().await?;
            Ok::<(), anyhow::Error>(())
        })
        .with_context(|| format!("uploading {uri}"))
    }
}
