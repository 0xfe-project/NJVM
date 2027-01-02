//! Dynamic Vulkan 1.2+ (`PhysicalStorageBuffer64`) backend for Linux and Windows.
//!
//! Dynamically loads `libvulkan.so.1` (Linux) or `vulkan-1.dll` (Windows) at runtime.
//! Zero Vulkan SDK headers or link-time library dependencies.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::collections::HashMap;
use std::ffi::{c_char, c_void};
use std::ptr;
use std::sync::Mutex;

use crate::{
    desc_blob, njvm_gpu_buf_t, njvm_gpu_desc_t, NJVM_GPU_ERR_ALLOC, NJVM_GPU_ERR_COMPILE,
    NJVM_GPU_ERR_DISPATCH, NJVM_GPU_ERR_FORMAT, NJVM_GPU_ERR_NO_DEVICE, NJVM_GPU_FORMAT_SPIRV,
    NJVM_GPU_MAX_PUSH_CONSTANTS, NJVM_GPU_OK,
};

// ---------------- Minimal Vulkan 1.2 ABI definitions ----------------

type VkResult = i32;
type VkBool32 = u32;
type VkFlags = u32;
type VkDeviceSize = u64;
type VkDeviceAddress = u64;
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
type VkSemaphore = u64;
type VkDescriptorSetLayout = u64;

const VK_SUCCESS: VkResult = 0;
const VK_API_VERSION_1_2: u32 = (1 << 22) | (2 << 12);

const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: u32 = 1000060000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES: u32 = 1000257000;
const VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO: u32 = 1000257001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1000059000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: u32 = 1000082000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES: u32 = 1000180000;

const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x0000_0002;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x0000_0020;
const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: VkFlags = 0x0002_0000;
const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x0000_0002;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x0000_0004;
const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: VkFlags = 0x0000_0002;
const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x0000_0001;
const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;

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
struct VkPhysicalDeviceProperties {
    apiVersion: u32,
    driverVersion: u32,
    vendorID: u32,
    deviceID: u32,
    deviceType: u32,
    deviceName: [c_char; 256],
    pipelineCacheUUID: [u8; 16],
    limits_and_sparse: [u8; 1024],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceFeatures {
    features: [u32; 55],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceBufferDeviceAddressFeatures {
    sType: u32,
    pNext: *mut c_void,
    bufferDeviceAddress: VkBool32,
    bufferDeviceAddressCaptureReplay: VkBool32,
    bufferDeviceAddressMultiDevice: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceShaderFloat16Int8Features {
    sType: u32,
    pNext: *mut c_void,
    shaderFloat16: VkBool32,
    shaderInt8: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceShaderAtomicInt64Features {
    sType: u32,
    pNext: *mut c_void,
    shaderBufferInt64Atomics: VkBool32,
    shaderSharedInt64Atomics: VkBool32,
}

#[repr(C)]
struct VkPhysicalDeviceFeatures2 {
    sType: u32,
    pNext: *mut c_void,
    features: VkPhysicalDeviceFeatures,
}

#[repr(C)]
#[derive(Clone, Copy)]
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
struct VkMemoryAllocateFlagsInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    deviceMask: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    sType: u32,
    pNext: *const c_void,
    allocationSize: VkDeviceSize,
    memoryTypeIndex: u32,
}

#[repr(C)]
struct VkBufferDeviceAddressInfo {
    sType: u32,
    pNext: *const c_void,
    buffer: VkBuffer,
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
struct VkPushConstantRange {
    stageFlags: VkFlags,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: VkFlags,
    setLayoutCount: u32,
    pSetLayouts: *const VkDescriptorSetLayout,
    pushConstantRangeCount: u32,
    pPushConstantRanges: *const VkPushConstantRange,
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
struct VkSubmitInfo {
    sType: u32,
    pNext: *const c_void,
    waitSemaphoreCount: u32,
    pWaitSemaphores: *const VkSemaphore,
    pWaitDstStageMask: *const VkFlags,
    commandBufferCount: u32,
    pCommandBuffers: *const VkCommandBuffer,
    signalSemaphoreCount: u32,
    pSignalSemaphores: *const VkSemaphore,
}

// ---------------- Dynamic loader (dlopen / LoadLibraryA) ----------------

#[cfg(target_os = "linux")]
mod dynlib {
    use std::ffi::{c_char, c_int, c_void};

    const RTLD_NOW: c_int = 2;
    const RTLD_LOCAL: c_int = 0;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub unsafe fn open_vulkan() -> *mut c_void {
        let p = dlopen(
            b"libvulkan.so.1\0".as_ptr() as *const c_char,
            RTLD_NOW | RTLD_LOCAL,
        );
        if !p.is_null() {
            return p;
        }
        dlopen(
            b"libvulkan.so\0".as_ptr() as *const c_char,
            RTLD_NOW | RTLD_LOCAL,
        )
    }

    pub unsafe fn sym(handle: *mut c_void, name: &[u8]) -> *mut c_void {
        dlsym(handle, name.as_ptr() as *const c_char)
    }

    pub unsafe fn close(handle: *mut c_void) {
        if !handle.is_null() {
            dlclose(handle);
        }
    }
}

#[cfg(target_os = "windows")]
mod dynlib {
    use std::ffi::{c_char, c_int, c_void};

    extern "system" {
        fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
        fn FreeLibrary(hLibModule: *mut c_void) -> c_int;
    }

    pub unsafe fn open_vulkan() -> *mut c_void {
        LoadLibraryA(b"vulkan-1.dll\0".as_ptr() as *const c_char)
    }

    pub unsafe fn sym(handle: *mut c_void, name: &[u8]) -> *mut c_void {
        GetProcAddress(handle, name.as_ptr() as *const c_char)
    }

    pub unsafe fn close(handle: *mut c_void) {
        if !handle.is_null() {
            FreeLibrary(handle);
        }
    }
}

type PFN_vkGetInstanceProcAddr =
    unsafe extern "system" fn(VkInstance, *const c_char) -> *const c_void;
type PFN_vkCreateInstance = unsafe extern "system" fn(
    *const VkInstanceCreateInfo,
    *const c_void,
    *mut VkInstance,
) -> VkResult;
type PFN_vkDestroyInstance = unsafe extern "system" fn(VkInstance, *const c_void);
type PFN_vkEnumeratePhysicalDevices =
    unsafe extern "system" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
type PFN_vkGetPhysicalDeviceProperties =
    unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
type PFN_vkGetPhysicalDeviceFeatures2 =
    unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2);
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
type PFN_vkDestroyDevice = unsafe extern "system" fn(VkDevice, *const c_void);
type PFN_vkGetDeviceQueue = unsafe extern "system" fn(VkDevice, u32, u32, *mut VkQueue);
type PFN_vkCreateBuffer = unsafe extern "system" fn(
    VkDevice,
    *const VkBufferCreateInfo,
    *const c_void,
    *mut VkBuffer,
) -> VkResult;
type PFN_vkDestroyBuffer = unsafe extern "system" fn(VkDevice, VkBuffer, *const c_void);
type PFN_vkGetBufferMemoryRequirements =
    unsafe extern "system" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
type PFN_vkAllocateMemory = unsafe extern "system" fn(
    VkDevice,
    *const VkMemoryAllocateInfo,
    *const c_void,
    *mut VkDeviceMemory,
) -> VkResult;
type PFN_vkFreeMemory = unsafe extern "system" fn(VkDevice, VkDeviceMemory, *const c_void);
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
type PFN_vkGetBufferDeviceAddress =
    unsafe extern "system" fn(VkDevice, *const VkBufferDeviceAddressInfo) -> VkDeviceAddress;
type PFN_vkCreateShaderModule = unsafe extern "system" fn(
    VkDevice,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut VkShaderModule,
) -> VkResult;
type PFN_vkDestroyShaderModule = unsafe extern "system" fn(VkDevice, VkShaderModule, *const c_void);
type PFN_vkCreatePipelineLayout = unsafe extern "system" fn(
    VkDevice,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut VkPipelineLayout,
) -> VkResult;
type PFN_vkDestroyPipelineLayout =
    unsafe extern "system" fn(VkDevice, VkPipelineLayout, *const c_void);
type PFN_vkCreateComputePipelines = unsafe extern "system" fn(
    VkDevice,
    VkPipelineCache,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;
type PFN_vkDestroyPipeline = unsafe extern "system" fn(VkDevice, VkPipeline, *const c_void);
type PFN_vkCreateCommandPool = unsafe extern "system" fn(
    VkDevice,
    *const VkCommandPoolCreateInfo,
    *const c_void,
    *mut VkCommandPool,
) -> VkResult;
type PFN_vkDestroyCommandPool = unsafe extern "system" fn(VkDevice, VkCommandPool, *const c_void);
type PFN_vkAllocateCommandBuffers = unsafe extern "system" fn(
    VkDevice,
    *const VkCommandBufferAllocateInfo,
    *mut VkCommandBuffer,
) -> VkResult;
type PFN_vkFreeCommandBuffers =
    unsafe extern "system" fn(VkDevice, VkCommandPool, u32, *const VkCommandBuffer);
type PFN_vkBeginCommandBuffer =
    unsafe extern "system" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
type PFN_vkEndCommandBuffer = unsafe extern "system" fn(VkCommandBuffer) -> VkResult;
type PFN_vkCmdBindPipeline = unsafe extern "system" fn(VkCommandBuffer, u32, VkPipeline);
type PFN_vkCmdPushConstants =
    unsafe extern "system" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void);
type PFN_vkCmdDispatch = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32);
type PFN_vkQueueSubmit =
    unsafe extern "system" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
type PFN_vkQueueWaitIdle = unsafe extern "system" fn(VkQueue) -> VkResult;

struct VkFns {
    destroy_instance: PFN_vkDestroyInstance,
    destroy_device: PFN_vkDestroyDevice,
    create_buffer: PFN_vkCreateBuffer,
    destroy_buffer: PFN_vkDestroyBuffer,
    get_buf_mem_req: PFN_vkGetBufferMemoryRequirements,
    alloc_mem: PFN_vkAllocateMemory,
    free_mem: PFN_vkFreeMemory,
    bind_buf_mem: PFN_vkBindBufferMemory,
    map_mem: PFN_vkMapMemory,
    unmap_mem: PFN_vkUnmapMemory,
    get_bda: PFN_vkGetBufferDeviceAddress,
    create_shader: PFN_vkCreateShaderModule,
    destroy_shader: PFN_vkDestroyShaderModule,
    create_layout: PFN_vkCreatePipelineLayout,
    destroy_layout: PFN_vkDestroyPipelineLayout,
    create_pipelines: PFN_vkCreateComputePipelines,
    destroy_pipeline: PFN_vkDestroyPipeline,
    create_cmd_pool: PFN_vkCreateCommandPool,
    destroy_cmd_pool: PFN_vkDestroyCommandPool,
    alloc_cmd_bufs: PFN_vkAllocateCommandBuffers,
    free_cmd_bufs: PFN_vkFreeCommandBuffers,
    begin_cmd: PFN_vkBeginCommandBuffer,
    end_cmd: PFN_vkEndCommandBuffer,
    cmd_bind_pipeline: PFN_vkCmdBindPipeline,
    cmd_push_constants: PFN_vkCmdPushConstants,
    cmd_dispatch: PFN_vkCmdDispatch,
    queue_submit: PFN_vkQueueSubmit,
    queue_wait_idle: PFN_vkQueueWaitIdle,
}

struct CachedPipeline {
    layout: VkPipelineLayout,
    pipeline: VkPipeline,
    push_size: u32,
}

struct VkBufferHandle {
    buffer: VkBuffer,
    memory: VkDeviceMemory,
}

struct VkContext {
    lib: *mut c_void,
    instance: VkInstance,
    device: VkDevice,
    queue: VkQueue,
    cmd_pool: VkCommandPool,
    mem_props: VkPhysicalDeviceMemoryProperties,
    fns: VkFns,
    pipelines: HashMap<usize, CachedPipeline>,
}

unsafe impl Send for VkContext {}

static STATE: Mutex<Option<VkContext>> = Mutex::new(None);

macro_rules! load_vk_fn {
    ($get_proc:expr, $inst:expr, $name:literal, $ty:ty) => {{
        let p = $get_proc($inst, concat!($name, "\0").as_ptr() as *const c_char);
        if p.is_null() {
            return Err(NJVM_GPU_ERR_NO_DEVICE);
        }
        std::mem::transmute::<*const c_void, $ty>(p)
    }};
}

unsafe fn create_context() -> Result<VkContext, i32> {
    let lib = dynlib::open_vulkan();
    if lib.is_null() {
        return Err(NJVM_GPU_ERR_NO_DEVICE);
    }
    let get_proc_raw = dynlib::sym(lib, b"vkGetInstanceProcAddr\0");
    if get_proc_raw.is_null() {
        dynlib::close(lib);
        return Err(NJVM_GPU_ERR_NO_DEVICE);
    }
    let get_proc: PFN_vkGetInstanceProcAddr = std::mem::transmute(get_proc_raw);
    let create_instance: PFN_vkCreateInstance = load_vk_fn!(
        get_proc,
        ptr::null_mut(),
        "vkCreateInstance",
        PFN_vkCreateInstance
    );

    let app = VkApplicationInfo {
        sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pNext: ptr::null(),
        pApplicationName: b"njvm-gpu-rt\0".as_ptr() as *const c_char,
        applicationVersion: 1,
        pEngineName: b"NJVM\0".as_ptr() as *const c_char,
        engineVersion: 1,
        apiVersion: VK_API_VERSION_1_2,
    };
    let ici = VkInstanceCreateInfo {
        sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        pApplicationInfo: &app,
        enabledLayerCount: 0,
        ppEnabledLayerNames: ptr::null(),
        enabledExtensionCount: 0,
        ppEnabledExtensionNames: ptr::null(),
    };
    let mut instance: VkInstance = ptr::null_mut();
    if create_instance(&ici, ptr::null(), &mut instance) != VK_SUCCESS {
        dynlib::close(lib);
        return Err(NJVM_GPU_ERR_NO_DEVICE);
    }

    let destroy_instance: PFN_vkDestroyInstance = load_vk_fn!(
        get_proc,
        instance,
        "vkDestroyInstance",
        PFN_vkDestroyInstance
    );
    let enum_devs: PFN_vkEnumeratePhysicalDevices = load_vk_fn!(
        get_proc,
        instance,
        "vkEnumeratePhysicalDevices",
        PFN_vkEnumeratePhysicalDevices
    );
    let get_props: PFN_vkGetPhysicalDeviceProperties = load_vk_fn!(
        get_proc,
        instance,
        "vkGetPhysicalDeviceProperties",
        PFN_vkGetPhysicalDeviceProperties
    );
    let get_feats2: PFN_vkGetPhysicalDeviceFeatures2 = load_vk_fn!(
        get_proc,
        instance,
        "vkGetPhysicalDeviceFeatures2",
        PFN_vkGetPhysicalDeviceFeatures2
    );
    let get_qf: PFN_vkGetPhysicalDeviceQueueFamilyProperties = load_vk_fn!(
        get_proc,
        instance,
        "vkGetPhysicalDeviceQueueFamilyProperties",
        PFN_vkGetPhysicalDeviceQueueFamilyProperties
    );
    let get_mem: PFN_vkGetPhysicalDeviceMemoryProperties = load_vk_fn!(
        get_proc,
        instance,
        "vkGetPhysicalDeviceMemoryProperties",
        PFN_vkGetPhysicalDeviceMemoryProperties
    );
    let create_device: PFN_vkCreateDevice =
        load_vk_fn!(get_proc, instance, "vkCreateDevice", PFN_vkCreateDevice);
    let get_queue: PFN_vkGetDeviceQueue =
        load_vk_fn!(get_proc, instance, "vkGetDeviceQueue", PFN_vkGetDeviceQueue);

    let mut count = 0u32;
    if enum_devs(instance, &mut count, ptr::null_mut()) != VK_SUCCESS || count == 0 {
        destroy_instance(instance, ptr::null());
        dynlib::close(lib);
        return Err(NJVM_GPU_ERR_NO_DEVICE);
    }
    let mut devs = vec![ptr::null_mut(); count as usize];
    if enum_devs(instance, &mut count, devs.as_mut_ptr()) != VK_SUCCESS {
        destroy_instance(instance, ptr::null());
        dynlib::close(lib);
        return Err(NJVM_GPU_ERR_NO_DEVICE);
    }

    // Pick first physical device with BDA + compute queue (prefer discrete GPU).
    let mut chosen: Option<(
        VkPhysicalDevice,
        u32,
        bool,
        VkPhysicalDeviceFeatures,
        VkPhysicalDeviceShaderFloat16Int8Features,
        VkPhysicalDeviceShaderAtomicInt64Features,
    )> = None;
    for dev in devs {
        let mut props: VkPhysicalDeviceProperties = std::mem::zeroed();
        get_props(dev, &mut props);
        if props.apiVersion < VK_API_VERSION_1_2 {
            continue;
        }
        let mut atomic64 = VkPhysicalDeviceShaderAtomicInt64Features {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES,
            pNext: ptr::null_mut(),
            shaderBufferInt64Atomics: 0,
            shaderSharedInt64Atomics: 0,
        };
        let mut f16i8 = VkPhysicalDeviceShaderFloat16Int8Features {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
            pNext: &mut atomic64 as *mut _ as *mut c_void,
            shaderFloat16: 0,
            shaderInt8: 0,
        };
        let mut bda = VkPhysicalDeviceBufferDeviceAddressFeatures {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
            pNext: &mut f16i8 as *mut _ as *mut c_void,
            bufferDeviceAddress: 0,
            bufferDeviceAddressCaptureReplay: 0,
            bufferDeviceAddressMultiDevice: 0,
        };
        let mut f2 = VkPhysicalDeviceFeatures2 {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            pNext: &mut bda as *mut _ as *mut c_void,
            features: std::mem::zeroed(),
        };
        get_feats2(dev, &mut f2);
        if bda.bufferDeviceAddress == 0 {
            continue;
        }

        let mut qcount = 0u32;
        get_qf(dev, &mut qcount, ptr::null_mut());
        let mut qprops = vec![std::mem::zeroed::<VkQueueFamilyProperties>(); qcount as usize];
        get_qf(dev, &mut qcount, qprops.as_mut_ptr());
        let Some(qidx) = qprops
            .iter()
            .position(|q| (q.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0)
        else {
            continue;
        };

        let is_discrete = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        if chosen.is_none() || (is_discrete && !chosen.as_ref().unwrap().2) {
            chosen = Some((dev, qidx as u32, is_discrete, f2.features, f16i8, atomic64));
        }
    }

    let Some((phys, q_family, _, core_feats, supported_f16i8, supported_atomic64)) = chosen else {
        destroy_instance(instance, ptr::null());
        dynlib::close(lib);
        return Err(NJVM_GPU_ERR_NO_DEVICE);
    };

    let mut mem_props: VkPhysicalDeviceMemoryProperties = std::mem::zeroed();
    get_mem(phys, &mut mem_props);

    let prio = 1.0f32;
    let qci = VkDeviceQueueCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queueFamilyIndex: q_family,
        queueCount: 1,
        pQueuePriorities: &prio,
    };
    let mut atomic64_enable = VkPhysicalDeviceShaderAtomicInt64Features {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES,
        pNext: ptr::null_mut(),
        shaderBufferInt64Atomics: supported_atomic64.shaderBufferInt64Atomics,
        shaderSharedInt64Atomics: supported_atomic64.shaderSharedInt64Atomics,
    };
    let mut f16i8_enable = VkPhysicalDeviceShaderFloat16Int8Features {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
        pNext: &mut atomic64_enable as *mut _ as *mut c_void,
        shaderFloat16: supported_f16i8.shaderFloat16,
        shaderInt8: supported_f16i8.shaderInt8,
    };
    let mut bda_enable = VkPhysicalDeviceBufferDeviceAddressFeatures {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
        pNext: &mut f16i8_enable as *mut _ as *mut c_void,
        bufferDeviceAddress: 1,
        bufferDeviceAddressCaptureReplay: 0,
        bufferDeviceAddressMultiDevice: 0,
    };
    let dci = VkDeviceCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        pNext: &mut bda_enable as *mut _ as *const c_void,
        flags: 0,
        queueCreateInfoCount: 1,
        pQueueCreateInfos: &qci,
        enabledLayerCount: 0,
        ppEnabledLayerNames: ptr::null(),
        enabledExtensionCount: 0,
        ppEnabledExtensionNames: ptr::null(),
        pEnabledFeatures: &core_feats,
    };
    let mut device: VkDevice = ptr::null_mut();
    if create_device(phys, &dci, ptr::null(), &mut device) != VK_SUCCESS {
        destroy_instance(instance, ptr::null());
        dynlib::close(lib);
        return Err(NJVM_GPU_ERR_NO_DEVICE);
    }

    let mut queue: VkQueue = ptr::null_mut();
    get_queue(device, q_family, 0, &mut queue);

    let fns = VkFns {
        destroy_instance,
        destroy_device: load_vk_fn!(get_proc, instance, "vkDestroyDevice", PFN_vkDestroyDevice),
        create_buffer: load_vk_fn!(get_proc, instance, "vkCreateBuffer", PFN_vkCreateBuffer),
        destroy_buffer: load_vk_fn!(get_proc, instance, "vkDestroyBuffer", PFN_vkDestroyBuffer),
        get_buf_mem_req: load_vk_fn!(
            get_proc,
            instance,
            "vkGetBufferMemoryRequirements",
            PFN_vkGetBufferMemoryRequirements
        ),
        alloc_mem: load_vk_fn!(get_proc, instance, "vkAllocateMemory", PFN_vkAllocateMemory),
        free_mem: load_vk_fn!(get_proc, instance, "vkFreeMemory", PFN_vkFreeMemory),
        bind_buf_mem: load_vk_fn!(
            get_proc,
            instance,
            "vkBindBufferMemory",
            PFN_vkBindBufferMemory
        ),
        map_mem: load_vk_fn!(get_proc, instance, "vkMapMemory", PFN_vkMapMemory),
        unmap_mem: load_vk_fn!(get_proc, instance, "vkUnmapMemory", PFN_vkUnmapMemory),
        get_bda: load_vk_fn!(
            get_proc,
            instance,
            "vkGetBufferDeviceAddress",
            PFN_vkGetBufferDeviceAddress
        ),
        create_shader: load_vk_fn!(
            get_proc,
            instance,
            "vkCreateShaderModule",
            PFN_vkCreateShaderModule
        ),
        destroy_shader: load_vk_fn!(
            get_proc,
            instance,
            "vkDestroyShaderModule",
            PFN_vkDestroyShaderModule
        ),
        create_layout: load_vk_fn!(
            get_proc,
            instance,
            "vkCreatePipelineLayout",
            PFN_vkCreatePipelineLayout
        ),
        destroy_layout: load_vk_fn!(
            get_proc,
            instance,
            "vkDestroyPipelineLayout",
            PFN_vkDestroyPipelineLayout
        ),
        create_pipelines: load_vk_fn!(
            get_proc,
            instance,
            "vkCreateComputePipelines",
            PFN_vkCreateComputePipelines
        ),
        destroy_pipeline: load_vk_fn!(
            get_proc,
            instance,
            "vkDestroyPipeline",
            PFN_vkDestroyPipeline
        ),
        create_cmd_pool: load_vk_fn!(
            get_proc,
            instance,
            "vkCreateCommandPool",
            PFN_vkCreateCommandPool
        ),
        destroy_cmd_pool: load_vk_fn!(
            get_proc,
            instance,
            "vkDestroyCommandPool",
            PFN_vkDestroyCommandPool
        ),
        alloc_cmd_bufs: load_vk_fn!(
            get_proc,
            instance,
            "vkAllocateCommandBuffers",
            PFN_vkAllocateCommandBuffers
        ),
        free_cmd_bufs: load_vk_fn!(
            get_proc,
            instance,
            "vkFreeCommandBuffers",
            PFN_vkFreeCommandBuffers
        ),
        begin_cmd: load_vk_fn!(
            get_proc,
            instance,
            "vkBeginCommandBuffer",
            PFN_vkBeginCommandBuffer
        ),
        end_cmd: load_vk_fn!(
            get_proc,
            instance,
            "vkEndCommandBuffer",
            PFN_vkEndCommandBuffer
        ),
        cmd_bind_pipeline: load_vk_fn!(
            get_proc,
            instance,
            "vkCmdBindPipeline",
            PFN_vkCmdBindPipeline
        ),
        cmd_push_constants: load_vk_fn!(
            get_proc,
            instance,
            "vkCmdPushConstants",
            PFN_vkCmdPushConstants
        ),
        cmd_dispatch: load_vk_fn!(get_proc, instance, "vkCmdDispatch", PFN_vkCmdDispatch),
        queue_submit: load_vk_fn!(get_proc, instance, "vkQueueSubmit", PFN_vkQueueSubmit),
        queue_wait_idle: load_vk_fn!(get_proc, instance, "vkQueueWaitIdle", PFN_vkQueueWaitIdle),
    };

    let cpci = VkCommandPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queueFamilyIndex: q_family,
    };
    let mut cmd_pool: VkCommandPool = 0;
    if (fns.create_cmd_pool)(device, &cpci, ptr::null(), &mut cmd_pool) != VK_SUCCESS {
        (fns.destroy_device)(device, ptr::null());
        (fns.destroy_instance)(instance, ptr::null());
        dynlib::close(lib);
        return Err(NJVM_GPU_ERR_NO_DEVICE);
    }

    Ok(VkContext {
        lib,
        instance,
        device,
        queue,
        cmd_pool,
        mem_props,
        fns,
        pipelines: HashMap::new(),
    })
}

/// Extract the first OpEntryPoint (opcode 15) name from a SPIR-V word stream,
/// returning a NUL-terminated UTF-8 byte vector (defaulting to `"main\0"`).
fn extract_spirv_entry_point(words: &[u32]) -> Vec<u8> {
    let mut i = 5usize; // skip 5-word SPIR-V header
    while i < words.len() {
        let word0 = words[i];
        let count = (word0 >> 16) as usize;
        let opcode = word0 & 0xFFFF;
        if count == 0 || i + count > words.len() {
            break;
        }
        if opcode == 15 && count >= 4 {
            let mut name = Vec::new();
            'outer: for &w in &words[i + 3..i + count] {
                for b in w.to_le_bytes() {
                    if b == 0 {
                        break 'outer;
                    }
                    name.push(b);
                }
            }
            if !name.is_empty() {
                name.push(0);
                return name;
            }
        }
        i += count;
    }
    b"main\0".to_vec()
}

fn find_mem_type(
    props: &VkPhysicalDeviceMemoryProperties,
    type_bits: u32,
    flags: VkFlags,
) -> Option<u32> {
    for i in 0..props.memoryTypeCount {
        if (type_bits & (1 << i)) != 0
            && (props.memoryTypes[i as usize].propertyFlags & flags) == flags
        {
            return Some(i);
        }
    }
    None
}

unsafe fn alloc_vk_buf(
    ctx: &VkContext,
    size: u64,
) -> Result<(njvm_gpu_buf_t, VkBufferHandle), i32> {
    let bci = VkBufferCreateInfo {
        sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        size,
        usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
    };
    let mut buffer: VkBuffer = 0;
    if (ctx.fns.create_buffer)(ctx.device, &bci, ptr::null(), &mut buffer) != VK_SUCCESS {
        return Err(NJVM_GPU_ERR_ALLOC);
    }
    let mut req: VkMemoryRequirements = std::mem::zeroed();
    (ctx.fns.get_buf_mem_req)(ctx.device, buffer, &mut req);
    let Some(mem_idx) = find_mem_type(
        &ctx.mem_props,
        req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    ) else {
        (ctx.fns.destroy_buffer)(ctx.device, buffer, ptr::null());
        return Err(NJVM_GPU_ERR_ALLOC);
    };
    let flags_info = VkMemoryAllocateFlagsInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        pNext: ptr::null(),
        flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
        deviceMask: 0,
    };
    let mai = VkMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: &flags_info as *const _ as *const c_void,
        allocationSize: req.size,
        memoryTypeIndex: mem_idx,
    };
    let mut memory: VkDeviceMemory = 0;
    if (ctx.fns.alloc_mem)(ctx.device, &mai, ptr::null(), &mut memory) != VK_SUCCESS {
        (ctx.fns.destroy_buffer)(ctx.device, buffer, ptr::null());
        return Err(NJVM_GPU_ERR_ALLOC);
    }
    if (ctx.fns.bind_buf_mem)(ctx.device, buffer, memory, 0) != VK_SUCCESS {
        (ctx.fns.free_mem)(ctx.device, memory, ptr::null());
        (ctx.fns.destroy_buffer)(ctx.device, buffer, ptr::null());
        return Err(NJVM_GPU_ERR_ALLOC);
    }
    let mut host_ptr: *mut c_void = ptr::null_mut();
    if (ctx.fns.map_mem)(ctx.device, memory, 0, size, 0, &mut host_ptr) != VK_SUCCESS {
        (ctx.fns.free_mem)(ctx.device, memory, ptr::null());
        (ctx.fns.destroy_buffer)(ctx.device, buffer, ptr::null());
        return Err(NJVM_GPU_ERR_ALLOC);
    }
    let bda_info = VkBufferDeviceAddressInfo {
        sType: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        pNext: ptr::null(),
        buffer,
    };
    let device_addr = (ctx.fns.get_bda)(ctx.device, &bda_info);
    let handle = VkBufferHandle { buffer, memory };
    let out = njvm_gpu_buf_t {
        host_ptr,
        device_addr,
        size,
        handle: ptr::null_mut(),
    };
    Ok((out, handle))
}

unsafe fn free_vk_buf(ctx: &VkContext, h: VkBufferHandle) {
    (ctx.fns.unmap_mem)(ctx.device, h.memory);
    (ctx.fns.destroy_buffer)(ctx.device, h.buffer, ptr::null());
    (ctx.fns.free_mem)(ctx.device, h.memory, ptr::null());
}

pub fn init() -> i32 {
    let mut guard = STATE.lock().unwrap();
    if guard.is_some() {
        return NJVM_GPU_OK;
    }
    match unsafe { create_context() } {
        Ok(ctx) => {
            *guard = Some(ctx);
            NJVM_GPU_OK
        }
        Err(e) => e,
    }
}

pub fn shutdown() {
    let mut guard = STATE.lock().unwrap();
    if let Some(ctx) = guard.take() {
        unsafe {
            for (_, p) in ctx.pipelines {
                (ctx.fns.destroy_pipeline)(ctx.device, p.pipeline, ptr::null());
                (ctx.fns.destroy_layout)(ctx.device, p.layout, ptr::null());
            }
            (ctx.fns.destroy_cmd_pool)(ctx.device, ctx.cmd_pool, ptr::null());
            (ctx.fns.destroy_device)(ctx.device, ptr::null());
            (ctx.fns.destroy_instance)(ctx.instance, ptr::null());
            dynlib::close(ctx.lib);
        }
    }
}

pub fn buf_alloc(size: u64, out: &mut njvm_gpu_buf_t) -> i32 {
    let mut guard = STATE.lock().unwrap();
    if guard.is_none() {
        match unsafe { create_context() } {
            Ok(ctx) => *guard = Some(ctx),
            Err(e) => return e,
        }
    }
    let ctx = guard.as_ref().unwrap();
    match unsafe { alloc_vk_buf(ctx, size) } {
        Ok((mut b, h)) => {
            b.handle = Box::into_raw(Box::new(h)) as *mut c_void;
            *out = b;
            NJVM_GPU_OK
        }
        Err(e) => e,
    }
}

pub fn buf_free(buf: &mut njvm_gpu_buf_t) {
    let guard = STATE.lock().unwrap();
    let Some(ctx) = guard.as_ref() else {
        return;
    };
    unsafe {
        let h = Box::from_raw(buf.handle as *mut VkBufferHandle);
        free_vk_buf(ctx, *h);
    }
}

pub unsafe fn dispatch(desc: *const njvm_gpu_desc_t, grid: [u32; 3], params: &[u8]) -> i32 {
    let d = &*desc;
    if d.format != NJVM_GPU_FORMAT_SPIRV {
        return NJVM_GPU_ERR_FORMAT;
    }
    let blob = match desc_blob(desc) {
        Ok(b) => b,
        Err(e) => return e,
    };
    if blob.len() < 20 || blob.len() % 4 != 0 {
        return NJVM_GPU_ERR_FORMAT;
    }

    let mut guard = STATE.lock().unwrap();
    if guard.is_none() {
        match create_context() {
            Ok(ctx) => *guard = Some(ctx),
            Err(e) => return e,
        }
    }
    let ctx = guard.as_mut().unwrap();

    // If params > 128 bytes, stage into a PhysicalStorageBuffer64 buffer and push its 8-byte BDA.
    let use_bda_fallback = params.len() > NJVM_GPU_MAX_PUSH_CONSTANTS
        || (d.param_size as usize) > NJVM_GPU_MAX_PUSH_CONSTANTS;
    let effective_push_size: u32 = if use_bda_fallback {
        8
    } else {
        (params.len() as u32).max(d.param_size.min(NJVM_GPU_MAX_PUSH_CONSTANTS as u32))
    };

    let key = desc as usize;
    if !ctx.pipelines.contains_key(&key) {
        let mut words = Vec::with_capacity(blob.len() / 4);
        for chunk in blob.chunks_exact(4) {
            words.push(u32::from_le_bytes(chunk.try_into().unwrap()));
        }
        let smci = VkShaderModuleCreateInfo {
            sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            codeSize: words.len() * 4,
            pCode: words.as_ptr(),
        };
        let mut shader: VkShaderModule = 0;
        if (ctx.fns.create_shader)(ctx.device, &smci, ptr::null(), &mut shader) != VK_SUCCESS {
            return NJVM_GPU_ERR_COMPILE;
        }
        let pc_range = VkPushConstantRange {
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: effective_push_size,
        };
        let plci = VkPipelineLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            setLayoutCount: 0,
            pSetLayouts: ptr::null(),
            pushConstantRangeCount: if effective_push_size > 0 { 1 } else { 0 },
            pPushConstantRanges: if effective_push_size > 0 {
                &pc_range
            } else {
                ptr::null()
            },
        };
        let mut layout: VkPipelineLayout = 0;
        if (ctx.fns.create_layout)(ctx.device, &plci, ptr::null(), &mut layout) != VK_SUCCESS {
            (ctx.fns.destroy_shader)(ctx.device, shader, ptr::null());
            return NJVM_GPU_ERR_COMPILE;
        }
        let entry_name = extract_spirv_entry_point(&words);
        let cpci = VkComputePipelineCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader,
                pName: entry_name.as_ptr() as *const c_char,
                pSpecializationInfo: ptr::null(),
            },
            layout,
            basePipelineHandle: 0,
            basePipelineIndex: -1,
        };
        let mut pipeline: VkPipeline = 0;
        let res = (ctx.fns.create_pipelines)(ctx.device, 0, 1, &cpci, ptr::null(), &mut pipeline);
        (ctx.fns.destroy_shader)(ctx.device, shader, ptr::null());
        if res != VK_SUCCESS {
            (ctx.fns.destroy_layout)(ctx.device, layout, ptr::null());
            return NJVM_GPU_ERR_COMPILE;
        }
        ctx.pipelines.insert(
            key,
            CachedPipeline {
                layout,
                pipeline,
                push_size: effective_push_size,
            },
        );
    }

    let cached = ctx.pipelines.get(&key).unwrap();
    let mut bda_staging: Option<(njvm_gpu_buf_t, VkBufferHandle)> = None;
    let bda_addr_bytes: [u8; 8];
    let push_bytes: &[u8] = if use_bda_fallback {
        match alloc_vk_buf(ctx, params.len() as u64) {
            Ok((b, h)) => {
                ptr::copy_nonoverlapping(params.as_ptr(), b.host_ptr as *mut u8, params.len());
                bda_addr_bytes = b.device_addr.to_le_bytes();
                bda_staging = Some((b, h));
                &bda_addr_bytes
            }
            Err(e) => return e,
        }
    } else {
        params
    };

    let cbai = VkCommandBufferAllocateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        pNext: ptr::null(),
        commandPool: ctx.cmd_pool,
        level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount: 1,
    };
    let mut cmd: VkCommandBuffer = ptr::null_mut();
    if (ctx.fns.alloc_cmd_bufs)(ctx.device, &cbai, &mut cmd) != VK_SUCCESS {
        if let Some((_, h)) = bda_staging {
            free_vk_buf(ctx, h);
        }
        return NJVM_GPU_ERR_DISPATCH;
    }

    let cbbi = VkCommandBufferBeginInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        pNext: ptr::null(),
        flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        pInheritanceInfo: ptr::null(),
    };
    (ctx.fns.begin_cmd)(cmd, &cbbi);
    (ctx.fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cached.pipeline);
    if !push_bytes.is_empty() && cached.push_size > 0 {
        let len = (push_bytes.len() as u32).min(cached.push_size);
        (ctx.fns.cmd_push_constants)(
            cmd,
            cached.layout,
            VK_SHADER_STAGE_COMPUTE_BIT,
            0,
            len,
            push_bytes.as_ptr() as *const c_void,
        );
    }
    (ctx.fns.cmd_dispatch)(cmd, grid[0], grid[1], grid[2]);
    (ctx.fns.end_cmd)(cmd);

    let submit = VkSubmitInfo {
        sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
        pNext: ptr::null(),
        waitSemaphoreCount: 0,
        pWaitSemaphores: ptr::null(),
        pWaitDstStageMask: ptr::null(),
        commandBufferCount: 1,
        pCommandBuffers: &cmd,
        signalSemaphoreCount: 0,
        pSignalSemaphores: ptr::null(),
    };
    let sres = (ctx.fns.queue_submit)(ctx.queue, 1, &submit, 0);
    let wres = if sres == VK_SUCCESS {
        (ctx.fns.queue_wait_idle)(ctx.queue)
    } else {
        sres
    };

    (ctx.fns.free_cmd_bufs)(ctx.device, ctx.cmd_pool, 1, &cmd);
    if let Some((_, h)) = bda_staging {
        free_vk_buf(ctx, h);
    }

    if wres == VK_SUCCESS {
        NJVM_GPU_OK
    } else {
        NJVM_GPU_ERR_DISPATCH
    }
}
