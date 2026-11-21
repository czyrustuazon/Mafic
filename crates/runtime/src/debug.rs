//! Validation layers + debug-utils messenger (M1a).
//!
//! Enabled with `VULKAN_LLM_VALIDATION=1`. If the Khronos validation layer is not
//! installed (no LunarG SDK), we warn and continue without it rather than failing.
//!
//! Every validation warning/error is logged and counted; binaries call
//! [`validation_issue_count`] after tearing down Vulkan objects to assert a clean run.

use ash::vk;
use ash::{Entry, Instance};
use std::ffi::{c_void, CStr};
use std::sync::atomic::{AtomicU32, Ordering};

pub const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";
pub const VALIDATION_ENV: &str = "VULKAN_LLM_VALIDATION";

static ISSUE_COUNT: AtomicU32 = AtomicU32::new(0);

/// Number of validation warnings + errors reported since process start.
pub fn validation_issue_count() -> u32 {
    ISSUE_COUNT.load(Ordering::Relaxed)
}

/// True when `VULKAN_LLM_VALIDATION` is set to a truthy value.
pub fn validation_requested() -> bool {
    match std::env::var(VALIDATION_ENV) {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "" | "0" | "false" | "off"),
        Err(_) => false,
    }
}

/// What the instance should enable, decided before `vkCreateInstance`.
pub struct DebugConfig {
    pub layers: Vec<&'static CStr>,
    pub extensions: Vec<&'static CStr>,
    /// Whether to create a debug-utils messenger (requires `VK_EXT_debug_utils`).
    pub messenger: bool,
}

impl DebugConfig {
    /// Checks the environment and the loader for the validation layer + debug-utils extension.
    pub fn detect(entry: &Entry) -> Self {
        let off = Self { layers: vec![], extensions: vec![], messenger: false };
        if !validation_requested() {
            return off;
        }

        let layers = unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
        let has_layer = layers
            .iter()
            .any(|l| l.layer_name_as_c_str().is_ok_and(|n| n == VALIDATION_LAYER));
        if !has_layer {
            log::warn!(
                "{VALIDATION_ENV} is set but {} is not installed; running without validation \
                 (install the LunarG Vulkan SDK)",
                VALIDATION_LAYER.to_string_lossy()
            );
            return off;
        }

        // debug_utils is usually exposed by the loader, and always by the validation layer.
        let ext_name = ash::ext::debug_utils::NAME;
        let has_ext = |layer: Option<&CStr>| {
            unsafe { entry.enumerate_instance_extension_properties(layer) }
                .unwrap_or_default()
                .iter()
                .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == ext_name))
        };
        let messenger = has_ext(None) || has_ext(Some(VALIDATION_LAYER));
        if !messenger {
            log::warn!("VK_EXT_debug_utils unavailable; validation messages go to the layer's default output only");
        }

        log::info!("Vulkan validation enabled ({})", VALIDATION_LAYER.to_string_lossy());
        Self {
            layers: vec![VALIDATION_LAYER],
            extensions: if messenger { vec![ext_name] } else { vec![] },
            messenger,
        }
    }
}

/// Messenger create info; also chained into `InstanceCreateInfo` so instance
/// creation/destruction is covered.
pub fn messenger_create_info() -> vk::DebugUtilsMessengerCreateInfoEXT<'static> {
    vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(
            vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                | vk::DebugUtilsMessageSeverityFlagsEXT::INFO
                | vk::DebugUtilsMessageSeverityFlagsEXT::VERBOSE,
        )
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
        )
        .pfn_user_callback(Some(debug_callback))
}

/// Owns the messenger; must be dropped (via [`DebugMessenger::destroy`]) before the instance.
pub struct DebugMessenger {
    loader: ash::ext::debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
}

impl DebugMessenger {
    pub fn new(entry: &Entry, instance: &Instance) -> anyhow::Result<Self> {
        let loader = ash::ext::debug_utils::Instance::new(entry, instance);
        let messenger =
            unsafe { loader.create_debug_utils_messenger(&messenger_create_info(), None)? };
        Ok(Self { loader, messenger })
    }

    /// # Safety
    /// Must be called before the owning instance is destroyed, exactly once.
    pub unsafe fn destroy(&mut self) {
        self.loader.destroy_debug_utils_messenger(self.messenger, None);
    }
}

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    let (id, msg) = if data.is_null() {
        ("?".into(), "(null callback data)".into())
    } else {
        let d = &*data;
        (
            d.message_id_name_as_c_str()
                .map(|s| s.to_string_lossy())
                .unwrap_or_else(|| "?".into()),
            d.message_as_c_str()
                .map(|s| s.to_string_lossy())
                .unwrap_or_else(|| "(no message)".into()),
        )
    };

    use vk::DebugUtilsMessageSeverityFlagsEXT as S;
    if severity.contains(S::ERROR) {
        ISSUE_COUNT.fetch_add(1, Ordering::Relaxed);
        log::error!(target: "vulkan", "[{types:?}] {id}: {msg}");
    } else if severity.contains(S::WARNING) {
        ISSUE_COUNT.fetch_add(1, Ordering::Relaxed);
        log::warn!(target: "vulkan", "[{types:?}] {id}: {msg}");
    } else if severity.contains(S::INFO) {
        log::debug!(target: "vulkan", "[{types:?}] {id}: {msg}");
    } else {
        log::trace!(target: "vulkan", "[{types:?}] {id}: {msg}");
    }

    // Never abort the call that triggered the message.
    vk::FALSE
}
