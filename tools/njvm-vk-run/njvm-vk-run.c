// njvm-vk-run: Self-contained Windows native Vulkan 1.2+ compute runner
// for NJVM SPIR-V 1.5 (PhysicalStorageBuffer64) compute kernels.
//
// Loads vulkan-1.dll dynamically (zero Vulkan SDK headers/libs required).
// Build (Windows clang):
//   clang.exe -O2 -o njvm-vk-run.exe njvm-vk-run.c

#define _CRT_SECURE_NO_WARNINGS
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

// ---------------- Minimal Vulkan 1.2 ABI definitions ----------------
typedef int32_t VkResult;
typedef uint32_t VkBool32;
typedef uint32_t VkFlags;
typedef uint64_t VkDeviceSize;
typedef uint64_t VkDeviceAddress;
typedef void *VkInstance;
typedef void *VkPhysicalDevice;
typedef void *VkDevice;
typedef void *VkQueue;
typedef void *VkCommandBuffer;
typedef uint64_t VkBuffer;
typedef uint64_t VkDeviceMemory;
typedef uint64_t VkShaderModule;
typedef uint64_t VkPipelineLayout;
typedef uint64_t VkPipeline;
typedef uint64_t VkPipelineCache;
typedef uint64_t VkCommandPool;
typedef uint64_t VkFence;
typedef uint64_t VkSemaphore;
typedef uint64_t VkDescriptorSetLayout;

#define VK_SUCCESS 0
#define VK_MAKE_API_VERSION(v, maj, min, pat) ((((uint32_t)(v)) << 29) | (((uint32_t)(maj)) << 22) | (((uint32_t)(min)) << 12) | ((uint32_t)(pat)))
#define VK_API_VERSION_1_2 VK_MAKE_API_VERSION(0, 1, 2, 0)
#define VK_VERSION_MAJOR(v) (((uint32_t)(v) >> 22) & 0x7Fu)
#define VK_VERSION_MINOR(v) (((uint32_t)(v) >> 12) & 0x3FFu)
#define VK_VERSION_PATCH(v) ((uint32_t)(v) & 0xFFFu)

#define VK_STRUCTURE_TYPE_APPLICATION_INFO 0
#define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO 1
#define VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO 2
#define VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO 3
#define VK_STRUCTURE_TYPE_SUBMIT_INFO 4
#define VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO 5
#define VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO 12
#define VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO 16
#define VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO 18
#define VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO 29
#define VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO 30
#define VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO 39
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO 40
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO 42
#define VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO 1000060000
#define VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO 1000257001
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES 1000257000

#define VK_QUEUE_COMPUTE_BIT 0x00000002u
#define VK_BUFFER_USAGE_STORAGE_BUFFER_BIT 0x00000020u
#define VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT 0x00020000u
#define VK_SHARING_MODE_EXCLUSIVE 0
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT 0x00000002u
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT 0x00000004u
#define VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT 0x00000002u
#define VK_SHADER_STAGE_COMPUTE_BIT 0x00000020u
#define VK_PIPELINE_BIND_POINT_COMPUTE 1
#define VK_COMMAND_BUFFER_LEVEL_PRIMARY 0
#define VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT 0x00000001u
#define VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU 2

typedef struct {
  uint32_t sType; const void *pNext; const char *pApplicationName; uint32_t applicationVersion;
  const char *pEngineName; uint32_t engineVersion; uint32_t apiVersion;
} VkApplicationInfo;

typedef struct {
  uint32_t sType; const void *pNext; VkFlags flags; const VkApplicationInfo *pApplicationInfo;
  uint32_t enabledLayerCount; const char *const *ppEnabledLayerNames;
  uint32_t enabledExtensionCount; const char *const *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct {
  uint32_t apiVersion; uint32_t driverVersion; uint32_t vendorID; uint32_t deviceID;
  uint32_t deviceType; char deviceName[256]; uint8_t pipelineCacheUUID[16];
  uint8_t limits_and_sparse[1024];
} VkPhysicalDeviceProperties;

typedef struct { uint32_t features[55]; } VkPhysicalDeviceFeatures;

typedef struct {
  uint32_t sType; void *pNext; VkBool32 bufferDeviceAddress;
  VkBool32 bufferDeviceAddressCaptureReplay; VkBool32 bufferDeviceAddressMultiDevice;
} VkPhysicalDeviceBufferDeviceAddressFeatures;

typedef struct {
  VkFlags queueFlags; uint32_t queueCount; uint32_t timestampValidBits;
  uint32_t minImageTransferGranularity[3];
} VkQueueFamilyProperties;

typedef struct { VkFlags propertyFlags; uint32_t heapIndex; } VkMemoryType;
typedef struct { VkDeviceSize size; VkFlags flags; } VkMemoryHeap;
typedef struct {
  uint32_t memoryTypeCount; VkMemoryType memoryTypes[32];
  uint32_t memoryHeapCount; VkMemoryHeap memoryHeaps[16];
} VkPhysicalDeviceMemoryProperties;

typedef struct {
  uint32_t sType; const void *pNext; VkFlags flags; uint32_t queueFamilyIndex;
  uint32_t queueCount; const float *pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct {
  uint32_t sType; const void *pNext; VkFlags flags;
  uint32_t queueCreateInfoCount; const VkDeviceQueueCreateInfo *pQueueCreateInfos;
  uint32_t enabledLayerCount; const char *const *ppEnabledLayerNames;
  uint32_t enabledExtensionCount; const char *const *ppEnabledExtensionNames;
  const VkPhysicalDeviceFeatures *pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct {
  uint32_t sType; const void *pNext; VkFlags flags; VkDeviceSize size;
  VkFlags usage; uint32_t sharingMode; uint32_t queueFamilyIndexCount; const uint32_t *pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct { VkDeviceSize size; VkDeviceSize alignment; uint32_t memoryTypeBits; } VkMemoryRequirements;

typedef struct {
  uint32_t sType; const void *pNext; VkFlags flags; uint32_t deviceMask;
} VkMemoryAllocateFlagsInfo;

typedef struct {
  uint32_t sType; const void *pNext; VkDeviceSize allocationSize; uint32_t memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct { uint32_t sType; const void *pNext; VkBuffer buffer; } VkBufferDeviceAddressInfo;

typedef struct {
  uint32_t sType; const void *pNext; VkFlags flags; size_t codeSize; const uint32_t *pCode;
} VkShaderModuleCreateInfo;

typedef struct { VkFlags stageFlags; uint32_t offset; uint32_t size; } VkPushConstantRange;

typedef struct {
  uint32_t sType; const void *pNext; VkFlags flags;
  uint32_t setLayoutCount; const VkDescriptorSetLayout *pSetLayouts;
  uint32_t pushConstantRangeCount; const VkPushConstantRange *pPushConstantRanges;
} VkPipelineLayoutCreateInfo;

typedef struct {
  uint32_t sType; const void *pNext; VkFlags flags; VkFlags stage;
  VkShaderModule module; const char *pName; const void *pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;

typedef struct {
  uint32_t sType; const void *pNext; VkFlags flags;
  VkPipelineShaderStageCreateInfo stage; VkPipelineLayout layout;
  VkPipeline basePipelineHandle; int32_t basePipelineIndex;
} VkComputePipelineCreateInfo;

typedef struct { uint32_t sType; const void *pNext; VkFlags flags; uint32_t queueFamilyIndex; } VkCommandPoolCreateInfo;
typedef struct { uint32_t sType; const void *pNext; VkCommandPool commandPool; uint32_t level; uint32_t commandBufferCount; } VkCommandBufferAllocateInfo;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; const void *pInheritanceInfo; } VkCommandBufferBeginInfo;

typedef struct {
  uint32_t sType; const void *pNext;
  uint32_t waitSemaphoreCount; const VkSemaphore *pWaitSemaphores; const VkFlags *pWaitDstStageMask;
  uint32_t commandBufferCount; const VkCommandBuffer *pCommandBuffers;
  uint32_t signalSemaphoreCount; const VkSemaphore *pSignalSemaphores;
} VkSubmitInfo;

// ---------------- Vulkan function pointers ----------------
typedef void (*PFN_vkVoidFunction)(void);
typedef PFN_vkVoidFunction (*PFN_vkGetInstanceProcAddr)(VkInstance, const char *);
typedef VkResult (*PFN_vkCreateInstance)(const VkInstanceCreateInfo *, const void *, VkInstance *);
typedef void (*PFN_vkDestroyInstance)(VkInstance, const void *);
typedef VkResult (*PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t *, VkPhysicalDevice *);
typedef void (*PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties *);
typedef void (*PFN_vkGetPhysicalDeviceFeatures)(VkPhysicalDevice, VkPhysicalDeviceFeatures *);
typedef void (*PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t *, VkQueueFamilyProperties *);
typedef void (*PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *);
typedef VkResult (*PFN_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo *, const void *, VkDevice *);
typedef void (*PFN_vkDestroyDevice)(VkDevice, const void *);
typedef void (*PFN_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue *);
typedef VkResult (*PFN_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo *, const void *, VkBuffer *);
typedef void (*PFN_vkDestroyBuffer)(VkDevice, VkBuffer, const void *);
typedef void (*PFN_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements *);
typedef VkResult (*PFN_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo *, const void *, VkDeviceMemory *);
typedef void (*PFN_vkFreeMemory)(VkDevice, VkDeviceMemory, const void *);
typedef VkResult (*PFN_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
typedef VkResult (*PFN_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void **);
typedef void (*PFN_vkUnmapMemory)(VkDevice, VkDeviceMemory);
typedef VkDeviceAddress (*PFN_vkGetBufferDeviceAddress)(VkDevice, const VkBufferDeviceAddressInfo *);
typedef VkResult (*PFN_vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo *, const void *, VkShaderModule *);
typedef void (*PFN_vkDestroyShaderModule)(VkDevice, VkShaderModule, const void *);
typedef VkResult (*PFN_vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo *, const void *, VkPipelineLayout *);
typedef void (*PFN_vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void *);
typedef VkResult (*PFN_vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo *, const void *, VkPipeline *);
typedef void (*PFN_vkDestroyPipeline)(VkDevice, VkPipeline, const void *);
typedef VkResult (*PFN_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo *, const void *, VkCommandPool *);
typedef void (*PFN_vkDestroyCommandPool)(VkDevice, VkCommandPool, const void *);
typedef VkResult (*PFN_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *);
typedef VkResult (*PFN_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo *);
typedef VkResult (*PFN_vkEndCommandBuffer)(VkCommandBuffer);
typedef void (*PFN_vkCmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline);
typedef void (*PFN_vkCmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void *);
typedef void (*PFN_vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
typedef VkResult (*PFN_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo *, VkFence);
typedef VkResult (*PFN_vkQueueWaitIdle)(VkQueue);

#define VK_CHECK(call) do { VkResult _r = (call); if (_r != VK_SUCCESS) { fprintf(stderr, "njvm-vk-run: %s failed with VkResult %d\n", #call, _r); return 1; } } while (0)

typedef struct {
  char name[64];
  size_t size;
  char in_path[512];
  char out_path[512];
  VkBuffer buf;
  VkDeviceMemory mem;
  VkDeviceAddress addr;
} NamedBuf;

typedef struct {
  char kind[16];
  char val[128];
} ArgSpec;

static uint8_t *read_file_all(const char *path, size_t *out_len) {
  FILE *f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "njvm-vk-run: cannot open %s\n", path); return NULL; }
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (sz < 0) { fclose(f); return NULL; }
  uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1);
  if (!buf) { fclose(f); return NULL; }
  if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
  fclose(f);
  *out_len = (size_t)sz;
  return buf;
}

static int parse_buf_spec(const char *s, NamedBuf *b) {
  memset(b, 0, sizeof(*b));
  char tmp[1024];
  strncpy(tmp, s, sizeof(tmp) - 1);
  char *p1 = strchr(tmp, ':');
  if (!p1) return 0;
  *p1 = 0;
  strncpy(b->name, tmp, sizeof(b->name) - 1);
  char *p2 = p1 + 1;
  char *p3 = strchr(p2, ':');
  if (p3) *p3 = 0;
  b->size = (size_t)strtoull(p2, NULL, 0);
  if (b->size == 0) return 0;
  while (p3) {
    char *tok = p3 + 1;
    // Note: Windows paths contain drive colon like C:\... so split on , instead of : for options
    p3 = strchr(tok, ',');
    if (p3) *p3 = 0;
    if (strncmp(tok, "in=", 3) == 0) strncpy(b->in_path, tok + 3, sizeof(b->in_path) - 1);
    else if (strncmp(tok, "out=", 4) == 0) strncpy(b->out_path, tok + 4, sizeof(b->out_path) - 1);
  }
  return 1;
}

int main(int argc, char **argv) {
  int info_only = 0;
  int dev_idx = -1;
  const char *spv_path = NULL;
  const char *entry = "main";
  uint32_t gx = 1, gy = 1, gz = 1;
  int warmup = 0, iters = 1;
  NamedBuf bufs[32]; int nbufs = 0;
  ArgSpec args[32]; int nargs = 0;

  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--info") == 0) { info_only = 1; }
    else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) { dev_idx = atoi(argv[++i]); }
    else if (strcmp(argv[i], "--entry") == 0 && i + 1 < argc) { entry = argv[++i]; }
    else if (strcmp(argv[i], "--grid") == 0 && i + 1 < argc) {
      gx = (uint32_t)strtoul(argv[++i], NULL, 0);
      if (i + 1 < argc && argv[i + 1][0] != '-') gy = (uint32_t)strtoul(argv[++i], NULL, 0);
      if (i + 1 < argc && argv[i + 1][0] != '-') gz = (uint32_t)strtoul(argv[++i], NULL, 0);
    } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
      warmup = atoi(argv[++i]);
    } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
      iters = atoi(argv[++i]); if (iters < 1) iters = 1;
    } else if (strcmp(argv[i], "--buf") == 0 && i + 1 < argc) {
      if (nbufs >= 32 || !parse_buf_spec(argv[++i], &bufs[nbufs])) { fprintf(stderr, "bad --buf\n"); return 2; }
      nbufs++;
    } else if (strcmp(argv[i], "--arg") == 0 && i + 1 < argc) {
      const char *s = argv[++i];
      const char *c = strchr(s, ':');
      if (!c || nargs >= 32) { fprintf(stderr, "bad --arg\n"); return 2; }
      size_t klen = (size_t)(c - s);
      if (klen >= 16) klen = 15;
      memcpy(args[nargs].kind, s, klen); args[nargs].kind[klen] = 0;
      strncpy(args[nargs].val, c + 1, sizeof(args[nargs].val) - 1);
      nargs++;
    } else if (!spv_path) {
      spv_path = argv[i];
    }
  }

  HMODULE vk = LoadLibraryA("vulkan-1.dll");
  if (!vk) { fprintf(stderr, "njvm-vk-run: failed to load vulkan-1.dll\n"); return 1; }
  PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)GetProcAddress(vk, "vkGetInstanceProcAddr");
  PFN_vkCreateInstance vkCreateInstance = (PFN_vkCreateInstance)vkGetInstanceProcAddr(NULL, "vkCreateInstance");

  VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "njvm-vk-run", 1, "NJVM", 1, VK_API_VERSION_1_2 };
  VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &app, 0, NULL, 0, NULL };
  VkInstance inst = NULL;
  VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

  #define LOAD(fn) PFN_##fn fn = (PFN_##fn)vkGetInstanceProcAddr(inst, #fn); if (!fn) { fprintf(stderr, "missing %s\n", #fn); return 1; }
  LOAD(vkDestroyInstance);
  LOAD(vkEnumeratePhysicalDevices);
  LOAD(vkGetPhysicalDeviceProperties);
  LOAD(vkGetPhysicalDeviceFeatures);
  LOAD(vkGetPhysicalDeviceQueueFamilyProperties);
  LOAD(vkGetPhysicalDeviceMemoryProperties);
  LOAD(vkCreateDevice);
  LOAD(vkDestroyDevice);
  LOAD(vkGetDeviceQueue);
  LOAD(vkCreateBuffer);
  LOAD(vkDestroyBuffer);
  LOAD(vkGetBufferMemoryRequirements);
  LOAD(vkAllocateMemory);
  LOAD(vkFreeMemory);
  LOAD(vkBindBufferMemory);
  LOAD(vkMapMemory);
  LOAD(vkUnmapMemory);
  LOAD(vkGetBufferDeviceAddress);
  LOAD(vkCreateShaderModule);
  LOAD(vkDestroyShaderModule);
  LOAD(vkCreatePipelineLayout);
  LOAD(vkDestroyPipelineLayout);
  LOAD(vkCreateComputePipelines);
  LOAD(vkDestroyPipeline);
  LOAD(vkCreateCommandPool);
  LOAD(vkDestroyCommandPool);
  LOAD(vkAllocateCommandBuffers);
  LOAD(vkBeginCommandBuffer);
  LOAD(vkEndCommandBuffer);
  LOAD(vkCmdBindPipeline);
  LOAD(vkCmdPushConstants);
  LOAD(vkCmdDispatch);
  LOAD(vkQueueSubmit);
  LOAD(vkQueueWaitIdle);

  uint32_t ndev = 0;
  VK_CHECK(vkEnumeratePhysicalDevices(inst, &ndev, NULL));
  if (ndev == 0) { fprintf(stderr, "no Vulkan devices\n"); return 1; }
  if (ndev > 16) ndev = 16;
  VkPhysicalDevice devs[16];
  VK_CHECK(vkEnumeratePhysicalDevices(inst, &ndev, devs));

  int chosen = 0;
  for (uint32_t i = 0; i < ndev; i++) {
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(devs[i], &props);
    if (info_only) {
      printf("[%u] %s (Vulkan %u.%u.%u, driver 0x%08x, type=%u)\n", i, props.deviceName,
             VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion),
             props.driverVersion, props.deviceType);
    }
    if (dev_idx < 0 && strstr(props.deviceName, "3080") != NULL) chosen = (int)i;
  }
  if (dev_idx >= 0 && (uint32_t)dev_idx < ndev) chosen = dev_idx;
  if (info_only || !spv_path) {
    vkDestroyInstance(inst, NULL);
    return info_only ? 0 : 2;
  }

  VkPhysicalDevice pdev = devs[chosen];
  VkPhysicalDeviceProperties chosen_props;
  vkGetPhysicalDeviceProperties(pdev, &chosen_props);
  printf("GPU: %s (Vulkan %u.%u.%u)\n", chosen_props.deviceName,
         VK_VERSION_MAJOR(chosen_props.apiVersion), VK_VERSION_MINOR(chosen_props.apiVersion), VK_VERSION_PATCH(chosen_props.apiVersion));

  // Find compute queue family
  uint32_t qcount = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qcount, NULL);
  VkQueueFamilyProperties qprops[32];
  if (qcount > 32) qcount = 32;
  vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qcount, qprops);
  uint32_t qfam = UINT32_MAX;
  for (uint32_t i = 0; i < qcount; i++) {
    if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
  }
  if (qfam == UINT32_MAX) { fprintf(stderr, "no compute queue\n"); return 1; }

  VkPhysicalDeviceFeatures supported_feats;
  vkGetPhysicalDeviceFeatures(pdev, &supported_feats);
  VkPhysicalDeviceBufferDeviceAddressFeatures bda_feat = {
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, NULL, 1, 0, 0
  };
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, qfam, 1, &prio };
  VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &bda_feat, 0, 1, &qci, 0, NULL, 0, NULL, &supported_feats };
  VkDevice dev = NULL;
  VK_CHECK(vkCreateDevice(pdev, &dci, NULL, &dev));
  VkQueue queue = NULL;
  vkGetDeviceQueue(dev, qfam, 0, &queue);

  VkPhysicalDeviceMemoryProperties mem_props;
  vkGetPhysicalDeviceMemoryProperties(pdev, &mem_props);

  // Allocate host-visible + coherent + device-address buffers
  for (int i = 0; i < nbufs; i++) {
    VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, bufs[i].size,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL };
    VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &bufs[i].buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, bufs[i].buf, &req);
    uint32_t mtype = UINT32_MAX;
    uint32_t want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t m = 0; m < mem_props.memoryTypeCount; m++) {
      if ((req.memoryTypeBits & (1u << m)) && (mem_props.memoryTypes[m].propertyFlags & want) == want) { mtype = m; break; }
    }
    if (mtype == UINT32_MAX) { fprintf(stderr, "no host-visible memory type\n"); return 1; }
    VkMemoryAllocateFlagsInfo maf = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, NULL, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0 };
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &maf, req.size, mtype };
    VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &bufs[i].mem));
    VK_CHECK(vkBindBufferMemory(dev, bufs[i].buf, bufs[i].mem, 0));
    VkBufferDeviceAddressInfo bda = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, bufs[i].buf };
    bufs[i].addr = vkGetBufferDeviceAddress(dev, &bda);
    void *mapped = NULL;
    VK_CHECK(vkMapMemory(dev, bufs[i].mem, 0, bufs[i].size, 0, &mapped));
    memset(mapped, 0, bufs[i].size);
    if (bufs[i].in_path[0]) {
      size_t flen = 0;
      uint8_t *fdata = read_file_all(bufs[i].in_path, &flen);
      if (!fdata) return 1;
      memcpy(mapped, fdata, flen < bufs[i].size ? flen : bufs[i].size);
      free(fdata);
    }
    vkUnmapMemory(dev, bufs[i].mem);
  }

  // Pack push constants with natural alignment (matching njvm-gpu-lower)
  uint8_t pc_bytes[256];
  memset(pc_bytes, 0, sizeof(pc_bytes));
  uint32_t pc_off = 0;
  for (int i = 0; i < nargs; i++) {
    if (strcmp(args[i].kind, "f32") == 0) {
      pc_off = (pc_off + 3u) & ~3u;
      float v = strtof(args[i].val, NULL);
      memcpy(pc_bytes + pc_off, &v, 4); pc_off += 4;
    } else if (strcmp(args[i].kind, "u32") == 0) {
      pc_off = (pc_off + 3u) & ~3u;
      uint32_t v = (uint32_t)strtoul(args[i].val, NULL, 0);
      memcpy(pc_bytes + pc_off, &v, 4); pc_off += 4;
    } else if (strcmp(args[i].kind, "i32") == 0) {
      pc_off = (pc_off + 3u) & ~3u;
      int32_t v = (int32_t)strtol(args[i].val, NULL, 0);
      memcpy(pc_bytes + pc_off, &v, 4); pc_off += 4;
    } else if (strcmp(args[i].kind, "u64") == 0) {
      pc_off = (pc_off + 7u) & ~7u;
      uint64_t v = (uint64_t)strtoull(args[i].val, NULL, 0);
      memcpy(pc_bytes + pc_off, &v, 8); pc_off += 8;
    } else if (strcmp(args[i].kind, "ptr") == 0) {
      pc_off = (pc_off + 7u) & ~7u;
      uint64_t addr = 0; int found = 0;
      for (int b = 0; b < nbufs; b++) {
        if (strcmp(bufs[b].name, args[i].val) == 0) { addr = bufs[b].addr; found = 1; break; }
      }
      if (!found) { fprintf(stderr, "unknown buffer %s\n", args[i].val); return 1; }
      memcpy(pc_bytes + pc_off, &addr, 8); pc_off += 8;
    } else {
      fprintf(stderr, "unknown arg kind %s\n", args[i].kind); return 1;
    }
  }
  uint32_t pc_size = (pc_off + 3u) & ~3u;

  // Load SPIR-V and build compute pipeline
  size_t spv_len = 0;
  uint8_t *spv_bytes = read_file_all(spv_path, &spv_len);
  if (!spv_bytes || spv_len % 4 != 0) { fprintf(stderr, "invalid spv\n"); return 1; }
  VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, spv_len, (const uint32_t *)spv_bytes };
  VkShaderModule sm = 0;
  VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm));
  free(spv_bytes);

  VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size };
  VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 0, NULL, pc_size > 0 ? 1u : 0u, pc_size > 0 ? &pcr : NULL };
  VkPipelineLayout playout = 0;
  VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &playout));

  VkComputePipelineCreateInfo cpci = {
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
    { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, entry, NULL },
    playout, 0, -1
  };
  VkPipeline pipe = 0;
  VK_CHECK(vkCreateComputePipelines(dev, 0, 1, &cpci, NULL, &pipe));

  VkCommandPoolCreateInfo cp_ci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, 0, qfam };
  VkCommandPool cpool = 0;
  VK_CHECK(vkCreateCommandPool(dev, &cp_ci, NULL, &cpool));
  VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
  VkCommandBuffer cb = NULL;
  VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
  VkCommandBufferBeginInfo cbbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0, NULL };
  VK_CHECK(vkBeginCommandBuffer(cb, &cbbi));
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
  if (pc_size > 0) vkCmdPushConstants(cb, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size, pc_bytes);
  vkCmdDispatch(cb, gx, gy, gz);
  VK_CHECK(vkEndCommandBuffer(cb));

  VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb, 0, NULL };
  LARGE_INTEGER qpf;
  QueryPerformanceFrequency(&qpf);
  double *times_ms = (double *)calloc((size_t)iters, sizeof(double));
  for (int run = -warmup; run < iters; run++) {
    LARGE_INTEGER t0, t1;
    QueryPerformanceCounter(&t0);
    VK_CHECK(vkQueueSubmit(queue, 1, &si, 0));
    VK_CHECK(vkQueueWaitIdle(queue));
    QueryPerformanceCounter(&t1);
    if (run >= 0) {
      times_ms[run] = (double)(t1.QuadPart - t0.QuadPart) * 1000.0 / (double)qpf.QuadPart;
    }
  }
  if (warmup > 0 || iters > 1) {
    double sum = 0.0;
    for (int i = 0; i < iters; i++) sum += times_ms[i];
    for (int i = 0; i < iters; i++) {
      for (int j = i + 1; j < iters; j++) {
        if (times_ms[j] < times_ms[i]) { double tmp = times_ms[i]; times_ms[i] = times_ms[j]; times_ms[j] = tmp; }
      }
    }
    double med = (iters % 2 == 1) ? times_ms[iters / 2] : 0.5 * (times_ms[iters / 2 - 1] + times_ms[iters / 2]);
    printf("TIMING min_ms=%.4f median_ms=%.4f avg_ms=%.4f iters=%d warmup=%d\n",
           times_ms[0], med, sum / (double)iters, iters, warmup);
  }
  free(times_ms);

  // Read back output buffers
  for (int i = 0; i < nbufs; i++) {
    if (bufs[i].out_path[0]) {
      void *mapped = NULL;
      VK_CHECK(vkMapMemory(dev, bufs[i].mem, 0, bufs[i].size, 0, &mapped));
      FILE *f = fopen(bufs[i].out_path, "wb");
      if (!f) { fprintf(stderr, "cannot write %s\n", bufs[i].out_path); return 1; }
      fwrite(mapped, 1, bufs[i].size, f);
      fclose(f);
      vkUnmapMemory(dev, bufs[i].mem);
    }
    vkDestroyBuffer(dev, bufs[i].buf, NULL);
    vkFreeMemory(dev, bufs[i].mem, NULL);
  }

  vkDestroyCommandPool(dev, cpool, NULL);
  vkDestroyPipeline(dev, pipe, NULL);
  vkDestroyPipelineLayout(dev, playout, NULL);
  vkDestroyShaderModule(dev, sm, NULL);
  vkDestroyDevice(dev, NULL);
  vkDestroyInstance(inst, NULL);
  printf("DISPATCH OK (grid=%ux%ux%u, entry=%s)\n", gx, gy, gz, entry);
  return 0;
}
