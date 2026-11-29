use std::fs::File;
use std::io::{BufReader, Error, ErrorKind, Read, Result};
use std::path::{Path, PathBuf};

fn resolve_file_or_nested(candidate: &Path) -> Option<PathBuf> {
    if candidate.is_file() {
        return Some(candidate.to_path_buf());
    }
    if candidate.is_dir() {
        if let Some(name) = candidate.file_name() {
            let nested = candidate.join(name);
            if nested.is_file() {
                return Some(nested);
            }
        }
    }
    None
}

fn alternate_idx_path(path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?.to_str()?;
    let alt_name = if name.contains("-idx3-ubyte") {
        name.replacen("-idx3-ubyte", ".idx3-ubyte", 1)
    } else if name.contains(".idx3-ubyte") {
        name.replacen(".idx3-ubyte", "-idx3-ubyte", 1)
    } else if name.contains("-idx1-ubyte") {
        name.replacen("-idx1-ubyte", ".idx1-ubyte", 1)
    } else if name.contains(".idx1-ubyte") {
        name.replacen(".idx1-ubyte", "-idx1-ubyte", 1)
    } else {
        return None;
    };
    Some(path.with_file_name(alt_name))
}

pub fn resolve_mnist_path(path: &str) -> Result<PathBuf> {
    let raw = Path::new(path);
    if let Some(found) = resolve_file_or_nested(raw) {
        return Ok(found);
    }
    if let Some(alt) = alternate_idx_path(raw) {
        if let Some(found) = resolve_file_or_nested(&alt) {
            return Ok(found);
        }
    }
    Err(Error::new(
        ErrorKind::NotFound,
        format!("MNIST file not found: {}", path),
    ))
}

pub fn load_mnist_labels(path: &str) -> Result<Vec<u8>> {
    let resolved = resolve_mnist_path(path)?;
    let mut file = BufReader::new(File::open(resolved)?);
    let mut magic_bytes = [0u8; 4];
    file.read_exact(&mut magic_bytes)?;
    let magic = u32::from_be_bytes(magic_bytes);
    if magic != 2049 {
        return Err(Error::new(ErrorKind::InvalidData, "Invalid magic number for MNIST labels file"));
    }

    let mut num_labels_bytes = [0u8; 4];
    file.read_exact(&mut num_labels_bytes)?;
    let num_labels = u32::from_be_bytes(num_labels_bytes);

    let mut labels = vec![0u8; num_labels as usize];
    file.read_exact(&mut labels)?;

    Ok(labels)
}

pub fn load_mnist_images(path: &str) -> Result<Vec<Vec<f32>>> {
    let resolved = resolve_mnist_path(path)?;
    let mut file = BufReader::new(File::open(resolved)?);
    let mut magic_bytes = [0u8; 4];
    file.read_exact(&mut magic_bytes)?;
    let magic = u32::from_be_bytes(magic_bytes);
    if magic != 2051 {
        return Err(Error::new(ErrorKind::InvalidData, "Invalid magic number for MNIST images file"));
    }

    let mut num_images_bytes = [0u8; 4];
    file.read_exact(&mut num_images_bytes)?;
    let num_images = u32::from_be_bytes(num_images_bytes);

    let mut num_rows_bytes = [0u8; 4];
    file.read_exact(&mut num_rows_bytes)?;
    let num_rows = u32::from_be_bytes(num_rows_bytes);

    let mut num_cols_bytes = [0u8; 4];
    file.read_exact(&mut num_cols_bytes)?;
    let num_cols = u32::from_be_bytes(num_cols_bytes);

    let image_size = (num_rows * num_cols) as usize;
    let mut images = Vec::with_capacity(num_images as usize);
    let mut image_bytes = vec![0u8; image_size];

    for _ in 0..num_images {
        file.read_exact(&mut image_bytes)?;
        let image_f32: Vec<f32> = image_bytes.iter().map(|&b| b as f32 / 255.0).collect();
        images.push(image_f32);
    }

    Ok(images)
}
