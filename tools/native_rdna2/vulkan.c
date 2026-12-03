// Headless Vulkan compute runner for vulkan_float.py. Binding 0 holds the
// input words, binding 1 receives the output words; LANES threads run in
// groups of 64.
//   vulkan list
//   vulkan DEVICE shader.spv inputs.bin outputs.bin WORDS LANES
// Device and driver facts are printed as key=value lines on stdout.
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(e) do { VkResult r_ = (e); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s = %d\n", #e, r_); exit(2); } } while (0)

static void *slurp(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    fseek(f, 0, SEEK_END);
    *size = (size_t)ftell(f);
    rewind(f);
    void *data = malloc(*size ? *size : 1);
    if (fread(data, 1, *size, f) != *size) { perror(path); exit(2); }
    fclose(f);
    return data;
}

static void describe(unsigned index, VkPhysicalDevice device) {
    VkPhysicalDeviceFloatControlsProperties floats = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
    VkPhysicalDeviceDriverProperties driver = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, &floats};
    VkPhysicalDeviceSubgroupProperties subgroup = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, &driver};
    VkPhysicalDeviceProperties2 p = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &subgroup};
    vkGetPhysicalDeviceProperties2(device, &p);
    printf("device=%u\nname=%s\nvendor_id=0x%04x\ndevice_id=0x%04x\n", index, p.properties.deviceName,
           p.properties.vendorID, p.properties.deviceID);
    printf("driver_name=%s\ndriver_info=%s\ndriver_version=0x%08x\napi_version=%u.%u.%u\nsubgroup_size=%u\n",
           driver.driverName, driver.driverInfo, p.properties.driverVersion, VK_API_VERSION_MAJOR(p.properties.apiVersion),
           VK_API_VERSION_MINOR(p.properties.apiVersion), VK_API_VERSION_PATCH(p.properties.apiVersion),
           subgroup.subgroupSize);
    printf("float32_denorm_preserve=%u\nfloat32_denorm_flush=%u\nfloat32_rte=%u\nfloat32_signed_zero_inf_nan=%u\n"
           "float16_denorm_preserve=%u\nfloat16_denorm_flush=%u\n\n",
           floats.shaderDenormPreserveFloat32, floats.shaderDenormFlushToZeroFloat32, floats.shaderRoundingModeRTEFloat32,
           floats.shaderSignedZeroInfNanPreserveFloat32, floats.shaderDenormPreserveFloat16,
           floats.shaderDenormFlushToZeroFloat16);
}

int main(int argc, char **argv) {
    int listing = argc == 2 && !strcmp(argv[1], "list");
    if (!listing && argc != 7) { fprintf(stderr, "usage: %s list | DEVICE SHADER INPUTS OUTPUTS WORDS LANES\n", argv[0]); return 2; }
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "tuxbox-native-rdna2", 0, 0, 0, VK_API_VERSION_1_2};
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app};
    VkInstance instance;
    CK(vkCreateInstance(&ici, 0, &instance));
    VkPhysicalDevice devices[16];
    uint32_t count = 16;
    CK(vkEnumeratePhysicalDevices(instance, &count, devices));
    if (listing) {
        for (unsigned i = 0; i < count; i++) describe(i, devices[i]);
        return 0;
    }
    unsigned index = (unsigned)atoi(argv[1]);
    if (index >= count) { fprintf(stderr, "no Vulkan device %u\n", index); return 2; }
    VkPhysicalDevice pd = devices[index];
    describe(index, pd);
    fflush(stdout);

    // Enable half-precision arithmetic and 16-bit storage only where offered.
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    VkPhysicalDeviceFeatures2 offered = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
    vkGetPhysicalDeviceFeatures2(pd, &offered);
    VkPhysicalDeviceVulkan12Features use12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features use11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &use12};
    use12.shaderFloat16 = f12.shaderFloat16;
    use11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;
    float priority = 1;
    VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, 0, 1, &priority};
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &use11, 0, 1, &qci};
    VkDevice d;
    CK(vkCreateDevice(pd, &dci, 0, &d));
    VkQueue queue;
    vkGetDeviceQueue(d, 0, 0, &queue);

    size_t code_size, in_size;
    void *code = slurp(argv[2], &code_size), *input = slurp(argv[3], &in_size);
    size_t out_size = (size_t)strtoul(argv[5], 0, 0) * 4, sizes[2] = {in_size, out_size};
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    VkBuffer buffers[2];
    VkDeviceMemory memory[2];
    void *mapped[2];
    for (int i = 0; i < 2; i++) {
        VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, sizes[i], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
        CK(vkCreateBuffer(d, &bci, 0, &buffers[i]));
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(d, buffers[i], &mr);
        uint32_t want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, t = 0;
        while (t < mp.memoryTypeCount && !((mr.memoryTypeBits >> t & 1) && (mp.memoryTypes[t].propertyFlags & want) == want)) t++;
        if (t == mp.memoryTypeCount) { fprintf(stderr, "no host-visible memory\n"); return 2; }
        VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, mr.size, t};
        CK(vkAllocateMemory(d, &mai, 0, &memory[i]));
        CK(vkBindBufferMemory(d, buffers[i], memory[i], 0));
        CK(vkMapMemory(d, memory[i], 0, sizes[i], 0, &mapped[i]));
    }
    memcpy(mapped[0], input, in_size);
    memset(mapped[1], 0xcd, out_size);  // guard: a word left unwritten shows as cdcdcdcd

    VkDescriptorSetLayoutBinding lb[2] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
                                          {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo lci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 2, lb};
    VkDescriptorSetLayout dsl;
    CK(vkCreateDescriptorSetLayout(d, &lci, 0, &dsl));
    VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl};
    VkPipelineLayout layout;
    CK(vkCreatePipelineLayout(d, &plci, 0, &layout));
    VkShaderModuleCreateInfo smci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, code_size, code};
    VkShaderModule module;
    CK(vkCreateShaderModule(d, &smci, 0, &module));
    VkComputePipelineCreateInfo cpci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, 0, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main"}, layout};
    VkPipeline pipeline;
    CK(vkCreateComputePipelines(d, 0, 1, &cpci, 0, &pipeline));
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dpci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 1, 1, &ps};
    VkDescriptorPool pool;
    CK(vkCreateDescriptorPool(d, &dpci, 0, &pool));
    VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, pool, 1, &dsl};
    VkDescriptorSet set;
    CK(vkAllocateDescriptorSets(d, &dsai, &set));
    VkDescriptorBufferInfo dbi[2] = {{buffers[0], 0, VK_WHOLE_SIZE}, {buffers[1], 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, set, 0, 0, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, dbi};
    vkUpdateDescriptorSets(d, 1, &w, 0, 0);

    VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    VkCommandPool cmd_pool;
    CK(vkCreateCommandPool(d, &cpi, 0, &cmd_pool));
    VkCommandBufferAllocateInfo cbai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, cmd_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cb;
    CK(vkAllocateCommandBuffers(d, &cbai, &cb));
    VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CK(vkBeginCommandBuffer(cb, &begin));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, 0);
    vkCmdDispatch(cb, (uint32_t)((strtoul(argv[6], 0, 0) + 63) / 64), 1, 1);
    VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, 0, 0, 0);
    CK(vkEndCommandBuffer(cb));
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &cb};
    CK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    CK(vkQueueWaitIdle(queue));
    FILE *out = fopen(argv[4], "wb");
    if (!out || fwrite(mapped[1], 1, out_size, out) != out_size) { perror(argv[4]); return 2; }
    fclose(out);
    vkDestroyDevice(d, 0);
    vkDestroyInstance(instance, 0);
    return 0;
}
