//! Replay a Code Finder detection dump without Python or an Android device.
use _native::mobile::{decode_image, Budget};
use serde_json::Value;
use std::{env, fs, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let file = args.get(1).ok_or("usage: decode_quad detection.json [budget-ms]")?;
    let path = Path::new(file);
    let dump: Value = serde_json::from_slice(&fs::read(path)?)?;
    let gray = fs::read(path.parent().unwrap().join(dump["lumaFile"].as_str().ok_or("missing lumaFile")?))?;
    let width = dump["width"].as_u64().ok_or("missing width")? as usize;
    let height = dump["height"].as_u64().ok_or("missing height")? as usize;
    let millis = args.get(2).map(|v| v.parse()).transpose()?.unwrap_or(20);
    for quad in dump["quads"].as_array().ok_or("missing quads")? {
        let p: Vec<f64> = quad["corners"].as_array().ok_or("missing corners")?.iter()
            .flat_map(|p| p.as_array().into_iter().flatten()).filter_map(Value::as_f64).collect();
        let corners: [f64;8] = p.try_into().map_err(|_| "expected four corners")?;
        let out = decode_image(&gray,width,height,corners,Budget { millis, ..Budget::default() })?;
        println!("{}", serde_json::json!({"id":quad["id"], "decode":out}));
    }
    Ok(())
}
