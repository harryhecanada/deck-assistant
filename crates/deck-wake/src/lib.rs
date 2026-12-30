pub mod detector;
pub mod features;
pub mod vad;
pub mod watchdog;

#[cfg(feature = "onnx")]
pub use detector::OnnxWakeDetector;
pub use detector::{StubEnergyWakeDetector, WakeDetection, WakeDetector, WakeError};
pub use features::{
    MonoFeatureFrame, MonoFeatures, F_MAX, F_MIN, HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE,
};
pub use vad::{EnergyVad, VadDecision, VadTransition};
pub use watchdog::{KwsWatchdog, StreamHealth};
