//! The float arrays of a NumPy `.npz` as training/train.py writes it with `np.savez`: a ZIP of stored (not
//! compressed) `.npy` files.  Arrays of another type (the `meta_*` integers) are left out.

use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub struct Array {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

fn u16_at(b: &[u8], at: usize) -> Result<usize, String> {
    b.get(at..at + 2).map(|s| u16::from_le_bytes([s[0], s[1]]) as usize).ok_or_else(|| "truncated".to_string())
}

fn u32_at(b: &[u8], at: usize) -> Result<usize, String> {
    b.get(at..at + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize).ok_or_else(|| "truncated".to_string())
}

/// Name (without `.npy`) → array.
pub fn read(zip: &[u8]) -> Result<HashMap<String, Array>, String> {
    // the end-of-central-directory record: 22 bytes and a comment, at the very end
    let end = (0..=zip.len().saturating_sub(22))
        .rev()
        .find(|&at| zip[at..].starts_with(b"PK\x05\x06"))
        .ok_or("not a ZIP: no end record")?;
    let (count, mut at) = (u16_at(zip, end + 10)?, u32_at(zip, end + 16)?);
    let mut arrays = HashMap::new();
    for _ in 0..count {
        if !zip.get(at..).is_some_and(|rest| rest.starts_with(b"PK\x01\x02")) {
            return Err("broken ZIP directory".into());
        }
        let (method, packed, size) = (u16_at(zip, at + 10)?, u32_at(zip, at + 20)?, u32_at(zip, at + 24)?);
        let (name_len, extra_len, comment_len) = (u16_at(zip, at + 28)?, u16_at(zip, at + 30)?, u16_at(zip, at + 32)?);
        let local = u32_at(zip, at + 42)?;
        let name = String::from_utf8_lossy(zip.get(at + 46..at + 46 + name_len).ok_or("truncated")?).into_owned();
        at += 46 + name_len + extra_len + comment_len;
        if method != 0 || packed != size {
            return Err(format!("{name} is compressed: save the model with np.savez, not np.savez_compressed"));
        }
        // the local header repeats the name and has its own extra field (numpy writes a zip64 one there)
        let start = local + 30 + u16_at(zip, local + 26)? + u16_at(zip, local + 28)?;
        let npy = zip.get(start..start + size).ok_or("truncated")?;
        if let Some(array) = parse_npy(npy).map_err(|e| format!("{name}: {e}"))? {
            arrays.insert(name.trim_end_matches(".npy").to_string(), array);
        }
    }
    Ok(arrays)
}

/// None for an array that is not little-endian float32.
fn parse_npy(npy: &[u8]) -> Result<Option<Array>, String> {
    if !npy.starts_with(b"\x93NUMPY") {
        return Err("not a .npy".into());
    }
    let (header_len, header_at) = match npy.get(6) {
        Some(1) => (u16_at(npy, 8)?, 10),
        Some(2) | Some(3) => (u32_at(npy, 8)?, 12),
        _ => return Err("unknown .npy version".into()),
    };
    let header = std::str::from_utf8(npy.get(header_at..header_at + header_len).ok_or("truncated")?).map_err(|e| e.to_string())?;
    if !header.contains("'descr': '<f4'") {
        return Ok(None);
    }
    if header.contains("'fortran_order': True") {
        return Err("Fortran order".into());
    }
    let shape = header.split("'shape': (").nth(1).and_then(|rest| rest.split(')').next()).ok_or("no shape")?;
    let shape: Vec<usize> =
        shape.split(',').map(str::trim).filter(|s| !s.is_empty()).map(|s| s.parse().map_err(|_| format!("shape {s:?}"))).collect::<Result<_, _>>()?;
    let data = &npy[header_at + header_len..];
    if data.len() != 4 * shape.iter().product::<usize>() {
        return Err(format!("{} bytes of data for the shape {shape:?}", data.len()));
    }
    let data = data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    Ok(Some(Array { shape, data }))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn npy(descr: &str, shape: &str, data: &[u8]) -> Vec<u8> {
        let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({shape}), }}");
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend((header.len() as u16).to_le_bytes());
        out.extend(header.as_bytes());
        out.extend(data);
        out
    }

    /// A ZIP of stored files, the local headers written the way numpy does: sizes unknown there (zip64 extra).
    pub(crate) fn zip(files: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let (mut out, mut directory) = (Vec::new(), Vec::new());
        for (name, data) in files {
            let local = out.len() as u32;
            out.extend(b"PK\x03\x04\x2d\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00");
            out.extend([0xff; 8]); // sizes: in the zip64 extra field
            out.extend((name.len() as u16).to_le_bytes());
            out.extend(20u16.to_le_bytes());
            out.extend(name.as_bytes());
            out.extend(b"\x01\x00\x10\x00");
            out.extend((data.len() as u64).to_le_bytes());
            out.extend((data.len() as u64).to_le_bytes());
            out.extend(data);
            directory.extend(b"PK\x01\x02\x2d\x03\x2d\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00");
            directory.extend((data.len() as u32).to_le_bytes());
            directory.extend((data.len() as u32).to_le_bytes());
            directory.extend((name.len() as u16).to_le_bytes());
            directory.extend([0; 12]);
            directory.extend(local.to_le_bytes());
            directory.extend(name.as_bytes());
        }
        let at = out.len() as u32;
        out.extend(&directory);
        out.extend(b"PK\x05\x06\x00\x00\x00\x00");
        out.extend((files.len() as u16).to_le_bytes());
        out.extend((files.len() as u16).to_le_bytes());
        out.extend((directory.len() as u32).to_le_bytes());
        out.extend(at.to_le_bytes());
        out.extend([0; 2]);
        out
    }

    pub(crate) fn floats(shape: &str, values: &[f32]) -> Vec<u8> {
        npy("<f4", shape, &values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
    }

    #[test]
    fn reads_float_arrays_and_skips_the_rest() {
        let file = zip(&[
            ("w.npy", floats("2, 3", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
            ("b.npy", floats("2,", &[0.5, -0.5])),
            ("meta_step.npy", npy("<i8", "", &7i64.to_le_bytes())),
        ]);
        let arrays = read(&file).unwrap();
        assert_eq!(arrays.len(), 2);
        assert_eq!(arrays["w"], Array { shape: vec![2, 3], data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0] });
        assert_eq!(arrays["b"], Array { shape: vec![2], data: vec![0.5, -0.5] });
    }

    #[test]
    fn says_what_is_wrong() {
        assert!(read(b"not a zip at all, but long enough").unwrap_err().contains("not a ZIP"));
        let short = zip(&[("w.npy", npy("<f4", "2, 3", &[0; 8]))]);
        assert!(read(&short).unwrap_err().contains("w.npy"));
    }
}
