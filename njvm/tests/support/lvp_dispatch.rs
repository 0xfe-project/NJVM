//! Minimal raw-FFI Vulkan 1.0 compute dispatcher for njvm::wgsl's descriptor-set (group/binding
//! storage buffer) memory model -- deliberately NOT the njvm-gpu-rt BDA/push-constant runtime,
//! which targets an incompatible binding model (no descriptor sets at all). Dynamically loads
//! libvulkan.so.1 at runtime; zero Vulkan SDK headers or link-time dependency, matching the
//! rest of this workspace's "no heavy external GPU crate" convention. Used only by
//! njvm/tests/wgsl_lvp_e2e.rs to execute njvm::wgsl-generated (naga wgsl->spv lowered) SPIR-V
//! for real on the Vulkan/Mesa lavapipe software rasterizer and check numeric results.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_void};
use std::ptr;

type VkResult = i32;
type VkFlags = u32;
type VkDeviceSize = u64;
type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
type VkCommandBuffer = *mut c_void;
type VkBuffer = u64;
type VkDeviceMemory = u64;
type VkShaderModule = u64;
type VkPipelineLayout = u64;
type VkPipeline = u64;
type VkPipelineCache = u64;
type VkCommandPool = u64;
type VkFence = u64;
type VkDescriptorSetLayout = u64;
type VkDescriptorPool = u64;
type VkDescriptorSet = u64;

const VK_SUCCESS: VkResult = 0;
const VK_API_VERSION_1_1: u32 = (1 << 22) | (1 << 12);

const ST_APPLICATION_INFO: u32 = 0;
const ST_INSTANCE_CREATE_INFO: u32 = 1;
const ST_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const ST_DEVICE_CREATE_INFO: u32 = 3;
const ST_SUBMIT_INFO: u32 = 4;
const ST_MEMORY_ALLOCATE_INFO: u32 = 5;
const ST_MEMORY_BARRIER: u32 = 8;
const ST_BUFFER_CREATE_INFO: u32 = 12;
const ST_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const ST_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const ST_WRITE_DESCRIPTOR_SET: u32 = 35;
const ST_SHADER_MODULE_CREATE_INFO: u32 = 16;
const ST_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const ST_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const ST_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const ST_COMMAND_POOL_CREATE_INFO: u32 = 39;
const ST_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const ST_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const ST_FENCE_CREATE_INFO: u32 = 8001;

const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x0000_0002;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x0000_0020;
const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x0000_0001;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x0000_0002;
const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x0000_0002;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x0000_0004;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x0000_0001;
const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
const VK_PIPELINE_STAGE_HOST_BIT: VkFlags = 0x0000_4000;
const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0100;
const VK_ACCESS_HOST_READ_BIT: VkFlags = 0x0000_2000;

#[repr(C)]
struct VkApplicationInfo {
    sType: u32,
    pNext: *const c_void,
    pApplicationName: *const c_char,
    applicationVersion: u32,
    pEngineName: *const c_char,
    engineVersion: u32,
    apiVersion: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    pApplicationInfo: *const VkApplicationInfo,
    enabledLayerCount: u32,
    ppEnabledLayerNames: *const *const c_char,
    enabledExtensionCount: u32,
    ppEnabledExtensionNames: *const *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceFeatures {
    features: [u32; 55],
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    queueFamilyIndex: u32,
    queueCount: u32,
    pQueuePriorities: *const f32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    queueCreateInfoCount: u32,
    pQueueCreateInfos: *const VkDeviceQueueCreateInfo,
    enabledLayerCount: u32,
    ppEnabledLayerNames: *const *const c_char,
    enabledExtensionCount: u32,
    ppEnabledExtensionNames: *const *const c_char,
    pEnabledFeatures: *const VkPhysicalDeviceFeatures,
}

#[repr(C)]
struct VkQueueFamilyProperties {
    queueFlags: VkFlags,
    queueCount: u32,
    timestampValidBits: u32,
    minImageTransferGranularity: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryType {
    propertyFlags: VkFlags,
    heapIndex: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryHeap {
    size: VkDeviceSize,
    flags: VkFlags,
}

#[repr(C)]
struct VkPhysicalDeviceMemoryProperties {
    memoryTypeCount: u32,
    memoryTypes: [VkMemoryType; 32],
    memoryHeapCount: u32,
    memoryHeaps: [VkMemoryHeap; 16],
}

#[repr(C)]
struct VkBufferCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    size: VkDeviceSize,
    usage: VkFlags,
    sharingMode: u32,
    queueFamilyIndexCount: u32,
    pQueueFamilyIndices: *const u32,
}

#[repr(C)]
struct VkMemoryRequirements {
    size: VkDeviceSize,
    alignment: VkDeviceSize,
    memoryTypeBits: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    sType: u32,
    pNext: *const c_void,
    allocationSize: VkDeviceSize,
    memoryTypeIndex: u32,
}

#[repr(C)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptorType: u32,
    descriptorCount: u32,
    stageFlags: VkFlags,
    pImmutableSamplers: *const c_void,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    bindingCount: u32,
    pBindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
struct VkDescriptorPoolSize {
    ty: u32,
    descriptorCount: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    maxSets: u32,
    poolSizeCount: u32,
    pPoolSizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    sType: u32,
    pNext: *const c_void,
    descriptorPool: VkDescriptorPool,
    descriptorSetCount: u32,
    pSetLayouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
struct VkDescriptorBufferInfo {
    buffer: VkBuffer,
    offset: VkDeviceSize,
    range: VkDeviceSize,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    sType: u32,
    pNext: *const c_void,
    dstSet: VkDescriptorSet,
    dstBinding: u32,
    dstArrayElement: u32,
    descriptorCount: u32,
    descriptorType: u32,
    pImageInfo: *const c_void,
    pBufferInfo: *const VkDescriptorBufferInfo,
    pTexelBufferView: *const c_void,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    codeSize: usize,
    pCode: *const u32,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    stage: VkFlags,
    module: VkShaderModule,
    pName: *const c_char,
    pSpecializationInfo: *const c_void,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    setLayoutCount: u32,
    pSetLayouts: *const VkDescriptorSetLayout,
    pushConstantRangeCount: u32,
    pPushConstantRanges: *const c_void,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    basePipelineHandle: VkPipeline,
    basePipelineIndex: i32,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    queueFamilyIndex: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    sType: u32,
    pNext: *const c_void,
    commandPool: VkCommandPool,
    level: u32,
    commandBufferCount: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    pInheritanceInfo: *const c_void,
}

#[repr(C)]
struct VkMemoryBarrier {
    sType: u32,
    pNext: *const c_void,
    srcAccessMask: VkFlags,
    dstAccessMask: VkFlags,
}

#[repr(C)]
struct VkSubmitInfo {
    sType: u32,
    pNext: *const c_void,
    waitSemaphoreCount: u32,
    pWaitSemaphores: *const c_void,
    pWaitDstStageMask: *const VkFlags,
    commandBufferCount: u32,
    pCommandBuffers: *const VkCommandBuffer,
    signalSemaphoreCount: u32,
    pSignalSemaphores: *const c_void,
}

#[repr(C)]
struct VkFenceCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
}

// ---------------- Dynamic loader ----------------

#[cfg(unix)]
unsafe fn load_lib() -> Option<*mut c_void> {
    use std::os::raw::c_int;
    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    }
    const RTLD_NOW: c_int = 2;
    for name in ["libvulkan.so.1\0", "libvulkan.so\0"] {
        let p = dlopen(name.as_ptr() as *const c_char, RTLD_NOW);
        if !p.is_null() {
            return Some(p);
        }
    }
    None
}

#[cfg(not(unix))]
unsafe fn load_lib() -> Option<*mut c_void> {
    None
}

#[cfg(unix)]
unsafe fn load_sym(handle: *mut c_void, name: &str) -> *mut c_void {
    extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    let cname = format!("{name}\0");
    dlsym(handle, cname.as_ptr() as *const c_char)
}

#[cfg(not(unix))]
unsafe fn load_sym(_handle: *mut c_void, _name: &str) -> *mut c_void {
    std::ptr::null_mut()
}

macro_rules! load_fn {
    ($handle:expr, $name:literal, $ty:ty) => {{
        let p = load_sym($handle, $name);
        if p.is_null() {
            return Err(format!("missing Vulkan symbol {}", $name));
        }
        std::mem::transmute::<*mut c_void, $ty>(p)
    }};
}

type PFN_vkCreateInstance = unsafe extern "system" fn(
    *const VkInstanceCreateInfo,
    *const c_void,
    *mut VkInstance,
) -> VkResult;
type PFN_vkGetInstanceProcAddr =
    unsafe extern "system" fn(VkInstance, *const c_char) -> *mut c_void;
type PFN_vkEnumeratePhysicalDevices =
    unsafe extern "system" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
type PFN_vkGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "system" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
type PFN_vkGetPhysicalDeviceMemoryProperties =
    unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
type PFN_vkCreateDevice = unsafe extern "system" fn(
    VkPhysicalDevice,
    *const VkDeviceCreateInfo,
    *const c_void,
    *mut VkDevice,
) -> VkResult;
type PFN_vkGetDeviceQueue = unsafe extern "system" fn(VkDevice, u32, u32, *mut VkQueue);
type PFN_vkCreateBuffer = unsafe extern "system" fn(
    VkDevice,
    *const VkBufferCreateInfo,
    *const c_void,
    *mut VkBuffer,
) -> VkResult;
type PFN_vkGetBufferMemoryRequirements =
    unsafe extern "system" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
type PFN_vkAllocateMemory = unsafe extern "system" fn(
    VkDevice,
    *const VkMemoryAllocateInfo,
    *const c_void,
    *mut VkDeviceMemory,
) -> VkResult;
type PFN_vkBindBufferMemory =
    unsafe extern "system" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
type PFN_vkMapMemory = unsafe extern "system" fn(
    VkDevice,
    VkDeviceMemory,
    VkDeviceSize,
    VkDeviceSize,
    VkFlags,
    *mut *mut c_void,
) -> VkResult;
type PFN_vkUnmapMemory = unsafe extern "system" fn(VkDevice, VkDeviceMemory);
type PFN_vkCreateDescriptorSetLayout = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut VkDescriptorSetLayout,
) -> VkResult;
type PFN_vkCreateDescriptorPool = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut VkDescriptorPool,
) -> VkResult;
type PFN_vkAllocateDescriptorSets = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorSetAllocateInfo,
    *mut VkDescriptorSet,
) -> VkResult;
type PFN_vkUpdateDescriptorSets =
    unsafe extern "system" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
type PFN_vkCreateShaderModule = unsafe extern "system" fn(
    VkDevice,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut VkShaderModule,
) -> VkResult;
type PFN_vkCreatePipelineLayout = unsafe extern "system" fn(
    VkDevice,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut VkPipelineLayout,
) -> VkResult;
type PFN_vkCreateComputePipelines = unsafe extern "system" fn(
    VkDevice,
    VkPipelineCache,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;
type PFN_vkCreateCommandPool = unsafe extern "system" fn(
    VkDevice,
    *const VkCommandPoolCreateInfo,
    *const c_void,
    *mut VkCommandPool,
) -> VkResult;
type PFN_vkAllocateCommandBuffers = unsafe extern "system" fn(
    VkDevice,
    *const VkCommandBufferAllocateInfo,
    *mut VkCommandBuffer,
) -> VkResult;
type PFN_vkBeginCommandBuffer =
    unsafe extern "system" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
type PFN_vkEndCommandBuffer = unsafe extern "system" fn(VkCommandBuffer) -> VkResult;
type PFN_vkCmdBindPipeline = unsafe extern "system" fn(VkCommandBuffer, u32, VkPipeline);
type PFN_vkCmdBindDescriptorSets = unsafe extern "system" fn(
    VkCommandBuffer,
    u32,
    VkPipelineLayout,
    u32,
    u32,
    *const VkDescriptorSet,
    u32,
    *const u32,
);
type PFN_vkCmdDispatch = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32);
type PFN_vkCmdPipelineBarrier = unsafe extern "system" fn(
    VkCommandBuffer,
    VkFlags,
    VkFlags,
    VkFlags,
    u32,
    *const VkMemoryBarrier,
    u32,
    *const c_void,
    u32,
    *const c_void,
);
type PFN_vkCreateFence = unsafe extern "system" fn(
    VkDevice,
    *const VkFenceCreateInfo,
    *const c_void,
    *mut VkFence,
) -> VkResult;
type PFN_vkQueueSubmit =
    unsafe extern "system" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
type PFN_vkWaitForFences =
    unsafe extern "system" fn(VkDevice, u32, *const VkFence, u32, u64) -> VkResult;
type PFN_vkDestroyInstance = unsafe extern "system" fn(VkInstance, *const c_void);

struct Fns {
    create_instance: PFN_vkCreateInstance,
    enum_phys: PFN_vkEnumeratePhysicalDevices,
    get_qfam_props: PFN_vkGetPhysicalDeviceQueueFamilyProperties,
    get_mem_props: PFN_vkGetPhysicalDeviceMemoryProperties,
    create_device: PFN_vkCreateDevice,
    get_queue: PFN_vkGetDeviceQueue,
    create_buffer: PFN_vkCreateBuffer,
    get_buf_mem_req: PFN_vkGetBufferMemoryRequirements,
    alloc_mem: PFN_vkAllocateMemory,
    bind_buf_mem: PFN_vkBindBufferMemory,
    map_mem: PFN_vkMapMemory,
    unmap_mem: PFN_vkUnmapMemory,
    create_ds_layout: PFN_vkCreateDescriptorSetLayout,
    create_ds_pool: PFN_vkCreateDescriptorPool,
    alloc_ds: PFN_vkAllocateDescriptorSets,
    update_ds: PFN_vkUpdateDescriptorSets,
    create_shader: PFN_vkCreateShaderModule,
    create_pipeline_layout: PFN_vkCreatePipelineLayout,
    create_compute_pipelines: PFN_vkCreateComputePipelines,
    create_cmd_pool: PFN_vkCreateCommandPool,
    alloc_cmd_bufs: PFN_vkAllocateCommandBuffers,
    begin_cmd_buf: PFN_vkBeginCommandBuffer,
    end_cmd_buf: PFN_vkEndCommandBuffer,
    cmd_bind_pipeline: PFN_vkCmdBindPipeline,
    cmd_bind_ds: PFN_vkCmdBindDescriptorSets,
    cmd_dispatch: PFN_vkCmdDispatch,
    cmd_barrier: PFN_vkCmdPipelineBarrier,
    create_fence: PFN_vkCreateFence,
    queue_submit: PFN_vkQueueSubmit,
    wait_fences: PFN_vkWaitForFences,
}

unsafe fn load_fns(handle: *mut c_void) -> Result<Fns, String> {
    Ok(Fns {
        create_instance: load_fn!(handle, "vkCreateInstance", PFN_vkCreateInstance),
        enum_phys: load_fn!(
            handle,
            "vkEnumeratePhysicalDevices",
            PFN_vkEnumeratePhysicalDevices
        ),
        get_qfam_props: load_fn!(
            handle,
            "vkGetPhysicalDeviceQueueFamilyProperties",
            PFN_vkGetPhysicalDeviceQueueFamilyProperties
        ),
        get_mem_props: load_fn!(
            handle,
            "vkGetPhysicalDeviceMemoryProperties",
            PFN_vkGetPhysicalDeviceMemoryProperties
        ),
        create_device: load_fn!(handle, "vkCreateDevice", PFN_vkCreateDevice),
        get_queue: load_fn!(handle, "vkGetDeviceQueue", PFN_vkGetDeviceQueue),
        create_buffer: load_fn!(handle, "vkCreateBuffer", PFN_vkCreateBuffer),
        get_buf_mem_req: load_fn!(
            handle,
            "vkGetBufferMemoryRequirements",
            PFN_vkGetBufferMemoryRequirements
        ),
        alloc_mem: load_fn!(handle, "vkAllocateMemory", PFN_vkAllocateMemory),
        bind_buf_mem: load_fn!(handle, "vkBindBufferMemory", PFN_vkBindBufferMemory),
        map_mem: load_fn!(handle, "vkMapMemory", PFN_vkMapMemory),
        unmap_mem: load_fn!(handle, "vkUnmapMemory", PFN_vkUnmapMemory),
        create_ds_layout: load_fn!(
            handle,
            "vkCreateDescriptorSetLayout",
            PFN_vkCreateDescriptorSetLayout
        ),
        create_ds_pool: load_fn!(handle, "vkCreateDescriptorPool", PFN_vkCreateDescriptorPool),
        alloc_ds: load_fn!(
            handle,
            "vkAllocateDescriptorSets",
            PFN_vkAllocateDescriptorSets
        ),
        update_ds: load_fn!(handle, "vkUpdateDescriptorSets", PFN_vkUpdateDescriptorSets),
        create_shader: load_fn!(handle, "vkCreateShaderModule", PFN_vkCreateShaderModule),
        create_pipeline_layout: load_fn!(
            handle,
            "vkCreatePipelineLayout",
            PFN_vkCreatePipelineLayout
        ),
        create_compute_pipelines: load_fn!(
            handle,
            "vkCreateComputePipelines",
            PFN_vkCreateComputePipelines
        ),
        create_cmd_pool: load_fn!(handle, "vkCreateCommandPool", PFN_vkCreateCommandPool),
        alloc_cmd_bufs: load_fn!(
            handle,
            "vkAllocateCommandBuffers",
            PFN_vkAllocateCommandBuffers
        ),
        begin_cmd_buf: load_fn!(handle, "vkBeginCommandBuffer", PFN_vkBeginCommandBuffer),
        end_cmd_buf: load_fn!(handle, "vkEndCommandBuffer", PFN_vkEndCommandBuffer),
        cmd_bind_pipeline: load_fn!(handle, "vkCmdBindPipeline", PFN_vkCmdBindPipeline),
        cmd_bind_ds: load_fn!(
            handle,
            "vkCmdBindDescriptorSets",
            PFN_vkCmdBindDescriptorSets
        ),
        cmd_dispatch: load_fn!(handle, "vkCmdDispatch", PFN_vkCmdDispatch),
        cmd_barrier: load_fn!(handle, "vkCmdPipelineBarrier", PFN_vkCmdPipelineBarrier),
        create_fence: load_fn!(handle, "vkCreateFence", PFN_vkCreateFence),
        queue_submit: load_fn!(handle, "vkQueueSubmit", PFN_vkQueueSubmit),
        wait_fences: load_fn!(handle, "vkWaitForFences", PFN_vkWaitForFences),
    })
}

unsafe fn create_instance_and_pick_device(
    fns: &Fns,
) -> Result<(VkInstance, VkPhysicalDevice, u32), String> {
    let app_info = VkApplicationInfo {
        sType: ST_APPLICATION_INFO,
        pNext: ptr::null(),
        pApplicationName: b"njvm-wgsl-lvp-test\0".as_ptr() as *const c_char,
        applicationVersion: 1,
        pEngineName: b"njvm\0".as_ptr() as *const c_char,
        engineVersion: 1,
        apiVersion: VK_API_VERSION_1_1,
    };
    let create_info = VkInstanceCreateInfo {
        sType: ST_INSTANCE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        pApplicationInfo: &app_info,
        enabledLayerCount: 0,
        ppEnabledLayerNames: ptr::null(),
        enabledExtensionCount: 0,
        ppEnabledExtensionNames: ptr::null(),
    };
    let mut instance: VkInstance = ptr::null_mut();
    let r = (fns.create_instance)(&create_info, ptr::null(), &mut instance);
    if r != VK_SUCCESS {
        return Err(format!("vkCreateInstance failed: {r}"));
    }

    let mut count: u32 = 0;
    (fns.enum_phys)(instance, &mut count, ptr::null_mut());
    if count == 0 {
        return Err("no Vulkan physical devices".into());
    }
    let mut devices = vec![ptr::null_mut(); count as usize];
    (fns.enum_phys)(instance, &mut count, devices.as_mut_ptr());

    for &pd in &devices {
        let mut qcount: u32 = 0;
        (fns.get_qfam_props)(pd, &mut qcount, ptr::null_mut());
        let mut qprops: Vec<VkQueueFamilyProperties> = (0..qcount)
            .map(|_| VkQueueFamilyProperties {
                queueFlags: 0,
                queueCount: 0,
                timestampValidBits: 0,
                minImageTransferGranularity: [0; 3],
            })
            .collect();
        (fns.get_qfam_props)(pd, &mut qcount, qprops.as_mut_ptr());
        for (i, q) in qprops.iter().enumerate() {
            if q.queueFlags & VK_QUEUE_COMPUTE_BIT != 0 {
                return Ok((instance, pd, i as u32));
            }
        }
    }
    Err("no physical device exposes a compute queue family".into())
}

unsafe fn find_memory_type(
    fns: &Fns,
    pd: VkPhysicalDevice,
    type_bits: u32,
    required: VkFlags,
) -> Result<u32, String> {
    let mut props = VkPhysicalDeviceMemoryProperties {
        memoryTypeCount: 0,
        memoryTypes: [VkMemoryType {
            propertyFlags: 0,
            heapIndex: 0,
        }; 32],
        memoryHeapCount: 0,
        memoryHeaps: [VkMemoryHeap { size: 0, flags: 0 }; 16],
    };
    (fns.get_mem_props)(pd, &mut props);
    for i in 0..props.memoryTypeCount {
        if (type_bits & (1 << i)) != 0
            && (props.memoryTypes[i as usize].propertyFlags & required) == required
        {
            return Ok(i);
        }
    }
    Err("no suitable memory type".into())
}

/// True if a Vulkan 1.1+ compute-capable device (the Mesa lavapipe software rasterizer in
/// this CI environment) can be reached at all.
pub fn vulkan_available() -> bool {
    unsafe {
        let Some(handle) = load_lib() else {
            return false;
        };
        let Ok(fns) = load_fns(handle) else {
            return false;
        };
        create_instance_and_pick_device(&fns).is_ok()
    }
}

unsafe fn create_buffer_and_memory(
    fns: &Fns,
    device: VkDevice,
    pd: VkPhysicalDevice,
    size: VkDeviceSize,
    usage: VkFlags,
) -> Result<(VkBuffer, VkDeviceMemory), String> {
    let buf_info = VkBufferCreateInfo {
        sType: ST_BUFFER_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        size,
        usage,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
    };
    let mut buffer: VkBuffer = 0;
    let r = (fns.create_buffer)(device, &buf_info, ptr::null(), &mut buffer);
    if r != VK_SUCCESS {
        return Err(format!("vkCreateBuffer failed: {r}"));
    }
    let mut req = VkMemoryRequirements {
        size: 0,
        alignment: 0,
        memoryTypeBits: 0,
    };
    (fns.get_buf_mem_req)(device, buffer, &mut req);
    let type_idx = find_memory_type(
        fns,
        pd,
        req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let alloc_info = VkMemoryAllocateInfo {
        sType: ST_MEMORY_ALLOCATE_INFO,
        pNext: ptr::null(),
        allocationSize: req.size,
        memoryTypeIndex: type_idx,
    };
    let mut mem: VkDeviceMemory = 0;
    let r = (fns.alloc_mem)(device, &alloc_info, ptr::null(), &mut mem);
    if r != VK_SUCCESS {
        return Err(format!("vkAllocateMemory failed: {r}"));
    }
    let r = (fns.bind_buf_mem)(device, buffer, mem, 0);
    if r != VK_SUCCESS {
        return Err(format!("vkBindBufferMemory failed: {r}"));
    }
    Ok((buffer, mem))
}

unsafe fn upload(
    fns: &Fns,
    device: VkDevice,
    mem: VkDeviceMemory,
    data: &[u8],
) -> Result<(), String> {
    let mut p: *mut c_void = ptr::null_mut();
    let r = (fns.map_mem)(device, mem, 0, data.len() as VkDeviceSize, 0, &mut p);
    if r != VK_SUCCESS {
        return Err(format!("vkMapMemory failed: {r}"));
    }
    ptr::copy_nonoverlapping(data.as_ptr(), p as *mut u8, data.len());
    (fns.unmap_mem)(device, mem);
    Ok(())
}

unsafe fn download(
    fns: &Fns,
    device: VkDevice,
    mem: VkDeviceMemory,
    out: &mut [u8],
) -> Result<(), String> {
    let mut p: *mut c_void = ptr::null_mut();
    let r = (fns.map_mem)(device, mem, 0, out.len() as VkDeviceSize, 0, &mut p);
    if r != VK_SUCCESS {
        return Err(format!("vkMapMemory failed: {r}"));
    }
    ptr::copy_nonoverlapping(p as *const u8, out.as_mut_ptr(), out.len());
    (fns.unmap_mem)(device, mem);
    Ok(())
}

/// Dispatch `spirv` (a module with a single compute entry point named `entry_point`, using
/// this backend's fixed binding layout: group(0) binding(0) a read_write storage buffer sized
/// `heap.len()`, group(0) binding(1) a read-only storage buffer holding `params`) with
/// `workgroups` workgroups on a real Vulkan device (the Mesa lavapipe software rasterizer in
/// this environment), then read the (possibly shader-modified) heap buffer back into `heap`.
pub fn dispatch_compute(
    spirv: &[u8],
    entry_point: &str,
    heap: &mut [u8],
    params: &[u8],
    workgroups: (u32, u32, u32),
) -> Result<(), String> {
    unsafe {
        let handle = load_lib().ok_or("libvulkan.so.1/libvulkan.so not found")?;
        let fns = load_fns(handle)?;
        let (_instance, pd, qfam) = create_instance_and_pick_device(&fns)?;

        let queue_priority: f32 = 1.0;
        let qci = VkDeviceQueueCreateInfo {
            sType: ST_DEVICE_QUEUE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueFamilyIndex: qfam,
            queueCount: 1,
            pQueuePriorities: &queue_priority,
        };
        let dci = VkDeviceCreateInfo {
            sType: ST_DEVICE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &qci,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: 0,
            ppEnabledExtensionNames: ptr::null(),
            pEnabledFeatures: ptr::null(),
        };
        let mut device: VkDevice = ptr::null_mut();
        let r = (fns.create_device)(pd, &dci, ptr::null(), &mut device);
        if r != VK_SUCCESS {
            return Err(format!("vkCreateDevice failed: {r}"));
        }
        let mut queue: VkQueue = ptr::null_mut();
        (fns.get_queue)(device, qfam, 0, &mut queue);

        let heap_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        let heap_len = heap.len().max(4) as VkDeviceSize;
        let (heap_buf, heap_mem) =
            create_buffer_and_memory(&fns, device, pd, heap_len, heap_usage)?;
        upload(&fns, device, heap_mem, heap)?;

        let params_len = params.len().max(4) as VkDeviceSize;
        let (params_buf, params_mem) = create_buffer_and_memory(
            &fns,
            device,
            pd,
            params_len,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        )?;
        if !params.is_empty() {
            upload(&fns, device, params_mem, params)?;
        }

        let bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
                pImmutableSamplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
                pImmutableSamplers: ptr::null(),
            },
        ];
        let dsl_ci = VkDescriptorSetLayoutCreateInfo {
            sType: ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            bindingCount: 2,
            pBindings: bindings.as_ptr(),
        };
        let mut set_layout: VkDescriptorSetLayout = 0;
        let r = (fns.create_ds_layout)(device, &dsl_ci, ptr::null(), &mut set_layout);
        if r != VK_SUCCESS {
            return Err(format!("vkCreateDescriptorSetLayout failed: {r}"));
        }

        let pool_size = VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount: 2,
        };
        let pool_ci = VkDescriptorPoolCreateInfo {
            sType: ST_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            maxSets: 1,
            poolSizeCount: 1,
            pPoolSizes: &pool_size,
        };
        let mut pool: VkDescriptorPool = 0;
        let r = (fns.create_ds_pool)(device, &pool_ci, ptr::null(), &mut pool);
        if r != VK_SUCCESS {
            return Err(format!("vkCreateDescriptorPool failed: {r}"));
        }

        let ds_alloc = VkDescriptorSetAllocateInfo {
            sType: ST_DESCRIPTOR_SET_ALLOCATE_INFO,
            pNext: ptr::null(),
            descriptorPool: pool,
            descriptorSetCount: 1,
            pSetLayouts: &set_layout,
        };
        let mut desc_set: VkDescriptorSet = 0;
        let r = (fns.alloc_ds)(device, &ds_alloc, &mut desc_set);
        if r != VK_SUCCESS {
            return Err(format!("vkAllocateDescriptorSets failed: {r}"));
        }

        let heap_info = VkDescriptorBufferInfo {
            buffer: heap_buf,
            offset: 0,
            range: heap_len,
        };
        let params_info = VkDescriptorBufferInfo {
            buffer: params_buf,
            offset: 0,
            range: params_len,
        };
        let writes = [
            VkWriteDescriptorSet {
                sType: ST_WRITE_DESCRIPTOR_SET,
                pNext: ptr::null(),
                dstSet: desc_set,
                dstBinding: 0,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pImageInfo: ptr::null(),
                pBufferInfo: &heap_info,
                pTexelBufferView: ptr::null(),
            },
            VkWriteDescriptorSet {
                sType: ST_WRITE_DESCRIPTOR_SET,
                pNext: ptr::null(),
                dstSet: desc_set,
                dstBinding: 1,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pImageInfo: ptr::null(),
                pBufferInfo: &params_info,
                pTexelBufferView: ptr::null(),
            },
        ];
        (fns.update_ds)(device, 2, writes.as_ptr(), 0, ptr::null());

        let shader_ci = VkShaderModuleCreateInfo {
            sType: ST_SHADER_MODULE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            codeSize: spirv.len(),
            pCode: spirv.as_ptr() as *const u32,
        };
        let mut shader: VkShaderModule = 0;
        let r = (fns.create_shader)(device, &shader_ci, ptr::null(), &mut shader);
        if r != VK_SUCCESS {
            return Err(format!("vkCreateShaderModule failed: {r}"));
        }

        let pl_ci = VkPipelineLayoutCreateInfo {
            sType: ST_PIPELINE_LAYOUT_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            setLayoutCount: 1,
            pSetLayouts: &set_layout,
            pushConstantRangeCount: 0,
            pPushConstantRanges: ptr::null(),
        };
        let mut pipeline_layout: VkPipelineLayout = 0;
        let r = (fns.create_pipeline_layout)(device, &pl_ci, ptr::null(), &mut pipeline_layout);
        if r != VK_SUCCESS {
            return Err(format!("vkCreatePipelineLayout failed: {r}"));
        }

        let entry_c = format!("{entry_point}\0");
        let stage = VkPipelineShaderStageCreateInfo {
            sType: ST_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module: shader,
            pName: entry_c.as_ptr() as *const c_char,
            pSpecializationInfo: ptr::null(),
        };
        let pipe_ci = VkComputePipelineCreateInfo {
            sType: ST_COMPUTE_PIPELINE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            stage,
            layout: pipeline_layout,
            basePipelineHandle: 0,
            basePipelineIndex: -1,
        };
        let mut pipeline: VkPipeline = 0;
        let r = (fns.create_compute_pipelines)(device, 0, 1, &pipe_ci, ptr::null(), &mut pipeline);
        if r != VK_SUCCESS {
            return Err(format!("vkCreateComputePipelines failed: {r}"));
        }

        let cp_ci = VkCommandPoolCreateInfo {
            sType: ST_COMMAND_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueFamilyIndex: qfam,
        };
        let mut cmd_pool: VkCommandPool = 0;
        let r = (fns.create_cmd_pool)(device, &cp_ci, ptr::null(), &mut cmd_pool);
        if r != VK_SUCCESS {
            return Err(format!("vkCreateCommandPool failed: {r}"));
        }
        let cb_alloc = VkCommandBufferAllocateInfo {
            sType: ST_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: ptr::null(),
            commandPool: cmd_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        let mut cmd_buf: VkCommandBuffer = ptr::null_mut();
        let r = (fns.alloc_cmd_bufs)(device, &cb_alloc, &mut cmd_buf);
        if r != VK_SUCCESS {
            return Err(format!("vkAllocateCommandBuffers failed: {r}"));
        }

        let begin_info = VkCommandBufferBeginInfo {
            sType: ST_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        (fns.begin_cmd_buf)(cmd_buf, &begin_info);
        (fns.cmd_bind_pipeline)(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        (fns.cmd_bind_ds)(
            cmd_buf,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            pipeline_layout,
            0,
            1,
            &desc_set,
            0,
            ptr::null(),
        );
        (fns.cmd_dispatch)(cmd_buf, workgroups.0, workgroups.1, workgroups.2);
        let barrier = VkMemoryBarrier {
            sType: ST_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_SHADER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_HOST_READ_BIT,
        };
        (fns.cmd_barrier)(
            cmd_buf,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,
            0,
            1,
            &barrier,
            0,
            ptr::null(),
            0,
            ptr::null(),
        );
        let r = (fns.end_cmd_buf)(cmd_buf);
        if r != VK_SUCCESS {
            return Err(format!("vkEndCommandBuffer failed: {r}"));
        }

        let fence_ci = VkFenceCreateInfo {
            sType: ST_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        let mut fence: VkFence = 0;
        let r = (fns.create_fence)(device, &fence_ci, ptr::null(), &mut fence);
        if r != VK_SUCCESS {
            return Err(format!("vkCreateFence failed: {r}"));
        }
        let submit = VkSubmitInfo {
            sType: ST_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &cmd_buf,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        let r = (fns.queue_submit)(queue, 1, &submit, fence);
        if r != VK_SUCCESS {
            return Err(format!("vkQueueSubmit failed: {r}"));
        }
        let r = (fns.wait_fences)(device, 1, &fence, 1, u64::MAX);
        if r != VK_SUCCESS {
            return Err(format!("vkWaitForFences failed: {r}"));
        }

        download(&fns, device, heap_mem, heap)?;
        Ok(())
    }
}
