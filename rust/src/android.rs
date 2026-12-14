//! Copy Java-owned buffers before decoding; contain every Rust panic at the ABI.
use crate::mobile::{decode_image, Budget};
use jni::objects::{JByteArray, JFloatArray, JObject};
use jni::sys::{jint, jstring};
use jni::JNIEnv;
use std::panic::{catch_unwind, AssertUnwindSafe};

#[no_mangle]
pub extern "system" fn Java_com_timhatch_codefinder_DmrsNative_decode(
    mut env: JNIEnv, _this: JObject, image: JByteArray, width: jint, height: jint,
    corners: JFloatArray, millis: jint, max_patterns: jint, top_k: jint,
) -> jstring {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if !(1..=4096).contains(&width) || !(1..=4096).contains(&height) {
            return Err("invalid image dimensions".into());
        }
        let len = env.get_array_length(&image).map_err(|e| e.to_string())?;
        if len != width*height || env.get_array_length(&corners).map_err(|e| e.to_string())? != 8 {
            return Err("expected packed luma and eight quad coordinates".into());
        }
        let mut points = [0.0f32;8];
        env.get_float_array_region(&corners,0,&mut points).map_err(|e| e.to_string())?;
        let pixels = env.convert_byte_array(&image).map_err(|e| e.to_string())?;
        let budget = Budget { millis: millis as u64, max_patterns: max_patterns as usize,
            top_k: top_k as usize, ..Budget::default() };
        let out = decode_image(&pixels,width as usize,height as usize,points.map(|x| x as f64),budget)
            .map_err(str::to_owned)?;
        serde_json::to_string(&out).map_err(|e| e.to_string())
    }));
    let (message, class) = match result {
        Ok(Ok(json)) => return match env.new_string(json) {
            Ok(s) => s.into_raw(),
            Err(_) => std::ptr::null_mut(), // JNI retains the allocation exception.
        },
        Ok(Err(message)) => (message, "java/lang/IllegalArgumentException"),
        Err(_) => ("native decoder panicked".into(), "java/lang/IllegalStateException"),
    };
    if !env.exception_check().unwrap_or(true) { let _ = env.throw_new(class,message); }
    std::ptr::null_mut()
}
