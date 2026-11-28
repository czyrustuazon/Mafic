//! M10: device-local allocations are reserved against the VRAM budget and released on drop.
//! Skips without a Vulkan 1.3 device.

use vulkan_llm_runtime::{DeviceBuffer, DeviceContext, MemClass};

#[test]
fn device_buffers_respect_budget() {
    let ctx = match DeviceContext::bootstrap() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping: no usable Vulkan device ({e:#})");
            return;
        }
    };
    const MIB: u64 = 1 << 20;
    let base = ctx.memory.used();
    ctx.memory.set_budget(base + 64 * MIB).unwrap();

    let a = DeviceBuffer::new_class(&ctx, 32 * MIB, MemClass::Weights).unwrap();
    assert!(ctx.memory.used_by(MemClass::Weights) >= 32 * MIB);
    let err = DeviceBuffer::new_class(&ctx, 48 * MIB, MemClass::KvCache).err().expect("over budget");
    let msg = format!("{err:#}");
    assert!(msg.contains("VRAM budget exceeded") && msg.contains("weights"), "{msg}");
    assert_eq!(ctx.memory.used_by(MemClass::KvCache), 0, "failed reservation must not leak");

    drop(a);
    assert_eq!(ctx.memory.used(), base);
    let b = DeviceBuffer::new_class(&ctx, 48 * MIB, MemClass::KvCache).unwrap();
    assert!(ctx.memory_report().contains("kv"));
    ctx.memory_check().unwrap();
    drop(b);
    assert_eq!(ctx.memory.used(), base);
}
