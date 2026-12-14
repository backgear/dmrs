//! Decode signed module evidence without requiring a Python runtime.
#[cfg_attr(not(feature = "python"), allow(dead_code))]
mod regret;
#[cfg(feature = "python")]
mod sampling;
#[cfg(feature = "python")]
mod filters;
#[cfg(feature = "python")]
mod phase;
#[cfg(feature = "python")]
mod steps;
#[cfg(feature = "python")]
mod python;
#[cfg(feature = "mobile")]
pub mod mobile;
#[cfg(feature = "jni")]
mod android;
