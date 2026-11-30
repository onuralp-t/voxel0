#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <SDL3/SDL.h>
#include <SDL3/SDL_gpu.h>

// ============================================================================
// Configuration
// ============================================================================

constexpr int32_t window_width_px_initial = 1280;
constexpr int32_t window_height_px_initial = 720;
constexpr char window_title_utf8[] = "Voxel Engine - Stage 3";

constexpr SDL_FColor sky_clear_color_rgba = {
    .r = 0.48f,
    .g = 0.70f,
    .b = 0.96f,
    .a = 1.00f,
};

constexpr float pi_f32 = 3.1415926535f;
constexpr float camera_fov_y_rad = 70.0f * (pi_f32 / 180.0f);
constexpr float camera_near_m = 0.1f;
constexpr float camera_far_m = 250.0f;
constexpr float camera_pitch_limit_rad = 89.0f * (pi_f32 / 180.0f);
constexpr float camera_move_speed_mps = 8.0f;
constexpr float camera_sprint_multiplier = 2.2f;
constexpr float camera_mouse_sensitivity_rad_per_px = 0.0022f;

constexpr int32_t chunk_size_x = 32;
constexpr int32_t chunk_size_y = 16;
constexpr int32_t chunk_size_z = 32;
constexpr int32_t chunk_volume_blocks = chunk_size_x * chunk_size_y * chunk_size_z;

constexpr uint32_t atlas_tile_size_px = 16;
constexpr uint32_t atlas_tile_count = 4;
constexpr uint32_t atlas_width_px = atlas_tile_size_px * atlas_tile_count;
constexpr uint32_t atlas_height_px = atlas_tile_size_px;

#ifdef NDEBUG
constexpr bool is_gpu_debug_enabled = false;
#else
constexpr bool is_gpu_debug_enabled = true;
#endif

static_assert(window_width_px_initial > 0);
static_assert(window_height_px_initial > 0);
static_assert(chunk_size_x > 0 && chunk_size_y > 0 && chunk_size_z > 0);
static_assert(atlas_tile_size_px == 16 && atlas_tile_count == 4);

// ============================================================================
// Math Layer (Column-Major, Right-Handed World -> SDL_GPU NDC [0, 1] Depth)
// ============================================================================

struct vec3 {
    float x;
    float y;
    float z;
};

struct mat4 {
    float m[16];
};

static_assert(sizeof(struct vec3) == 3 * sizeof(float));
static_assert(sizeof(struct mat4) == 16 * sizeof(float));

static struct vec3 vec3_add(struct vec3 a, struct vec3 b)
{
    return (struct vec3){ a.x + b.x, a.y + b.y, a.z + b.z };
}

static struct vec3 vec3_sub(struct vec3 a, struct vec3 b)
{
    return (struct vec3){ a.x - b.x, a.y - b.y, a.z - b.z };
}

static struct vec3 vec3_scale(struct vec3 v, float s)
{
    return (struct vec3){ v.x * s, v.y * s, v.z * s };
}

static struct vec3 vec3_cross(struct vec3 a, struct vec3 b)
{
    return (struct vec3){
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

static float vec3_dot(struct vec3 a, struct vec3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static struct vec3 vec3_normalize(struct vec3 v)
{
    const float len_sq = vec3_dot(v, v);
    assert(len_sq > 1e-12f);
    const float inv_len = 1.0f / sqrtf(len_sq);
    return vec3_scale(v, inv_len);
}

static struct mat4 mat4_multiply(struct mat4 lhs, struct mat4 rhs)
{
    struct mat4 out = {};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            out.m[col * 4 + row] =
                lhs.m[0 * 4 + row] * rhs.m[col * 4 + 0] +
                lhs.m[1 * 4 + row] * rhs.m[col * 4 + 1] +
                lhs.m[2 * 4 + row] * rhs.m[col * 4 + 2] +
                lhs.m[3 * 4 + row] * rhs.m[col * 4 + 3];
        }
    }
    return out;
}

static struct mat4 mat4_perspective_zo(
    float fov_y_rad,
    float aspect_ratio,
    float near_m,
    float far_m)
{
    assert(fov_y_rad > 0.0f && fov_y_rad < pi_f32);
    assert(aspect_ratio > 0.0f);
    assert(near_m > 0.0f && far_m > near_m);

    const float focal_len = 1.0f / tanf(fov_y_rad * 0.5f);
    const float depth_scale = far_m / (near_m - far_m);

    struct mat4 out = {};
    out.m[0 * 4 + 0] = focal_len / aspect_ratio;
    out.m[1 * 4 + 1] = focal_len;
    out.m[2 * 4 + 2] = depth_scale;
    out.m[2 * 4 + 3] = -1.0f;
    out.m[3 * 4 + 2] = near_m * depth_scale;
    return out;
}

static struct mat4 mat4_look_at(struct vec3 eye_m, struct vec3 target_m, struct vec3 world_up)
{
    const struct vec3 forward = vec3_normalize(vec3_sub(target_m, eye_m));
    const struct vec3 right = vec3_normalize(vec3_cross(forward, world_up));
    const struct vec3 up = vec3_cross(right, forward);

    struct mat4 out = {};
    out.m[0 * 4 + 0] = right.x;
    out.m[1 * 4 + 0] = right.y;
    out.m[2 * 4 + 0] = right.z;
    out.m[3 * 4 + 0] = -vec3_dot(right, eye_m);

    out.m[0 * 4 + 1] = up.x;
    out.m[1 * 4 + 1] = up.y;
    out.m[2 * 4 + 1] = up.z;
    out.m[3 * 4 + 1] = -vec3_dot(up, eye_m);

    out.m[0 * 4 + 2] = -forward.x;
    out.m[1 * 4 + 2] = -forward.y;
    out.m[2 * 4 + 2] = -forward.z;
    out.m[3 * 4 + 2] = vec3_dot(forward, eye_m);

    out.m[3 * 4 + 3] = 1.0f;
    return out;
}

// ============================================================================
// Shared Interface Types (Platform <-> Higher Layers)
// ============================================================================

struct voxel_vertex {
    float position_m[3];
    float uv[2];
    float shade;
};

static_assert(sizeof(struct voxel_vertex) == 6 * sizeof(float));

struct platform_input {
    float mouse_delta_x_px;
    float mouse_delta_y_px;
    bool is_forward_down;
    bool is_backward_down;
    bool is_left_down;
    bool is_right_down;
    bool is_up_down;
    bool is_down_down;
    bool is_sprint_down;
    bool is_mouse_captured;
    bool should_quit;
};

// ============================================================================
// Lower Layer: Platform & GPU Renderer
// ============================================================================

struct gpu_mesh {
    SDL_GPUBuffer *vertex_buffer;
    SDL_GPUBuffer *index_buffer;
    uint32_t index_count;
};

struct gpu_atlas {
    SDL_GPUTexture *texture;
    SDL_GPUSampler *sampler;
};

struct gpu_context {
    SDL_Window *window;
    SDL_GPUDevice *device;
    SDL_GPUGraphicsPipeline *pipeline;
    SDL_GPUTexture *depth_texture;
    SDL_GPUTextureFormat depth_format;
    uint32_t depth_width_px;
    uint32_t depth_height_px;
    uint32_t viewport_width_px;
    uint32_t viewport_height_px;
    bool is_sdl_video_initialized;
    bool is_window_claimed;
};

static SDL_GPUTextureFormat choose_depth_format(SDL_GPUDevice *device)
{
    assert(device != nullptr);

    constexpr SDL_GPUTextureFormat candidates[] = {
        SDL_GPU_TEXTUREFORMAT_D32_FLOAT,
        SDL_GPU_TEXTUREFORMAT_D24_UNORM,
        SDL_GPU_TEXTUREFORMAT_D16_UNORM,
    };

    for (size_t i = 0; i < SDL_arraysize(candidates); ++i) {
        if (SDL_GPUTextureSupportsFormat(
                device,
                candidates[i],
                SDL_GPU_TEXTURETYPE_2D,
                SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET)) {
            return candidates[i];
        }
    }

    return SDL_GPU_TEXTUREFORMAT_INVALID;
}

static SDL_GPUShader *load_spirv_shader(
    SDL_GPUDevice *device,
    const char *filename_rel,
    SDL_GPUShaderStage stage,
    uint32_t num_samplers,
    uint32_t num_uniform_buffers)
{
    assert(device != nullptr);
    assert(filename_rel != nullptr);

    const char *base_path = SDL_GetBasePath();
    if (base_path == nullptr) {
        SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "SDL_GetBasePath failed: %s", SDL_GetError());
        return nullptr;
    }

    char full_path[512];
    const int written = SDL_snprintf(full_path, sizeof(full_path), "%s%s", base_path, filename_rel);
    assert(written > 0 && (size_t)written < sizeof(full_path));

    size_t code_size_bytes = 0;
    void *code_bytes = SDL_LoadFile(full_path, &code_size_bytes);
    if (code_bytes == nullptr) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "Failed to load shader '%s': %s",
            full_path,
            SDL_GetError());
        return nullptr;
    }
    assert(code_size_bytes > 0);
    assert((code_size_bytes % 4) == 0);

    const SDL_GPUShaderCreateInfo shader_info = {
        .code = (const Uint8 *)code_bytes,
        .code_size = code_size_bytes,
        .entrypoint = "main",
        .format = SDL_GPU_SHADERFORMAT_SPIRV,
        .stage = stage,
        .num_samplers = num_samplers,
        .num_uniform_buffers = num_uniform_buffers,
    };

    SDL_GPUShader *shader = SDL_CreateGPUShader(device, &shader_info);
    SDL_free(code_bytes);

    if (shader == nullptr) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_CreateGPUShader failed for '%s': %s",
            full_path,
            SDL_GetError());
        return nullptr;
    }

    return shader;
}

static SDL_GPUGraphicsPipeline *create_voxel_pipeline(
    SDL_GPUDevice *device,
    SDL_Window *window,
    SDL_GPUTextureFormat depth_format)
{
    assert(device != nullptr);
    assert(window != nullptr);
    assert(depth_format != SDL_GPU_TEXTUREFORMAT_INVALID);

    SDL_GPUShader *vertex_shader = load_spirv_shader(
        device,
        "voxel.vert.spv",
        SDL_GPU_SHADERSTAGE_VERTEX,
        0,
        1);
    if (vertex_shader == nullptr) {
        return nullptr;
    }

    SDL_GPUShader *fragment_shader = load_spirv_shader(
        device,
        "voxel.frag.spv",
        SDL_GPU_SHADERSTAGE_FRAGMENT,
        1,
        0);
    if (fragment_shader == nullptr) {
        SDL_ReleaseGPUShader(device, vertex_shader);
        return nullptr;
    }

    const SDL_GPUVertexBufferDescription vertex_buffer_descs[] = {
        {
            .slot = 0,
            .pitch = sizeof(struct voxel_vertex),
            .input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX,
        },
    };

    const SDL_GPUVertexAttribute vertex_attributes[] = {
        {
            .location = 0,
            .buffer_slot = 0,
            .format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3,
            .offset = offsetof(struct voxel_vertex, position_m),
        },
        {
            .location = 1,
            .buffer_slot = 0,
            .format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2,
            .offset = offsetof(struct voxel_vertex, uv),
        },
        {
            .location = 2,
            .buffer_slot = 0,
            .format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT,
            .offset = offsetof(struct voxel_vertex, shade),
        },
    };

    const SDL_GPUColorTargetDescription color_target_descs[] = {
        {
            .format = SDL_GetGPUSwapchainTextureFormat(device, window),
        },
    };

    const SDL_GPUGraphicsPipelineCreateInfo pipeline_info = {
        .vertex_shader = vertex_shader,
        .fragment_shader = fragment_shader,
        .vertex_input_state = {
            .vertex_buffer_descriptions = vertex_buffer_descs,
            .num_vertex_buffers = SDL_arraysize(vertex_buffer_descs),
            .vertex_attributes = vertex_attributes,
            .num_vertex_attributes = SDL_arraysize(vertex_attributes),
        },
        .primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST,
        .rasterizer_state = {
            .fill_mode = SDL_GPU_FILLMODE_FILL,
            .cull_mode = SDL_GPU_CULLMODE_BACK,
            .front_face = SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE,
        },
        .depth_stencil_state = {
            .compare_op = SDL_GPU_COMPAREOP_LESS,
            .enable_depth_test = true,
            .enable_depth_write = true,
        },
        .target_info = {
            .color_target_descriptions = color_target_descs,
            .num_color_targets = SDL_arraysize(color_target_descs),
            .depth_stencil_format = depth_format,
            .has_depth_stencil_target = true,
        },
    };

    SDL_GPUGraphicsPipeline *pipeline = SDL_CreateGPUGraphicsPipeline(device, &pipeline_info);

    SDL_ReleaseGPUShader(device, vertex_shader);
    SDL_ReleaseGPUShader(device, fragment_shader);

    if (pipeline == nullptr) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_CreateGPUGraphicsPipeline failed: %s",
            SDL_GetError());
        return nullptr;
    }

    return pipeline;
}

static bool gpu_ensure_depth_texture(
    struct gpu_context *ctx,
    uint32_t width_px,
    uint32_t height_px)
{
    assert(ctx != nullptr);
    assert(ctx->device != nullptr);
    assert(width_px > 0 && height_px > 0);

    if (ctx->depth_texture != nullptr &&
        ctx->depth_width_px == width_px &&
        ctx->depth_height_px == height_px) {
        return true;
    }

    if (ctx->depth_texture != nullptr) {
        SDL_ReleaseGPUTexture(ctx->device, ctx->depth_texture);
        ctx->depth_texture = nullptr;
        ctx->depth_width_px = 0;
        ctx->depth_height_px = 0;
    }

    const SDL_GPUTextureCreateInfo depth_info = {
        .type = SDL_GPU_TEXTURETYPE_2D,
        .format = ctx->depth_format,
        .usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET,
        .width = width_px,
        .height = height_px,
        .layer_count_or_depth = 1,
        .num_levels = 1,
        .sample_count = SDL_GPU_SAMPLECOUNT_1,
    };

    ctx->depth_texture = SDL_CreateGPUTexture(ctx->device, &depth_info);
    if (ctx->depth_texture == nullptr) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_CreateGPUTexture (depth) failed: %s",
            SDL_GetError());
        return false;
    }

    ctx->depth_width_px = width_px;
    ctx->depth_height_px = height_px;
    return true;
}

static void encode_mesh_render_pass(
    SDL_GPUCommandBuffer *command_buffer,
    SDL_GPUGraphicsPipeline *pipeline,
    SDL_GPUTexture *swapchain_texture,
    SDL_GPUTexture *depth_texture,
    SDL_FColor clear_color_rgba,
    const struct gpu_atlas *atlas,
    const struct gpu_mesh *mesh)
{
    assert(command_buffer != nullptr);
    assert(pipeline != nullptr);
    assert(swapchain_texture != nullptr);
    assert(depth_texture != nullptr);
    assert(atlas != nullptr && atlas->texture != nullptr && atlas->sampler != nullptr);
    assert(mesh != nullptr && mesh->vertex_buffer != nullptr && mesh->index_buffer != nullptr);
    assert(mesh->index_count > 0);

    const SDL_GPUColorTargetInfo color_target_info = {
        .texture = swapchain_texture,
        .clear_color = clear_color_rgba,
        .load_op = SDL_GPU_LOADOP_CLEAR,
        .store_op = SDL_GPU_STOREOP_STORE,
    };

    const SDL_GPUDepthStencilTargetInfo depth_target_info = {
        .texture = depth_texture,
        .clear_depth = 1.0f,
        .load_op = SDL_GPU_LOADOP_CLEAR,
        .store_op = SDL_GPU_STOREOP_DONT_CARE,
        .stencil_load_op = SDL_GPU_LOADOP_DONT_CARE,
        .stencil_store_op = SDL_GPU_STOREOP_DONT_CARE,
        .cycle = true,
    };

    SDL_GPURenderPass *render_pass = SDL_BeginGPURenderPass(
        command_buffer,
        &color_target_info,
        1,
        &depth_target_info);
    assert(render_pass != nullptr);

    SDL_BindGPUGraphicsPipeline(render_pass, pipeline);

    const SDL_GPUBufferBinding vertex_binding = {
        .buffer = mesh->vertex_buffer,
        .offset = 0,
    };
    SDL_BindGPUVertexBuffers(render_pass, 0, &vertex_binding, 1);

    const SDL_GPUBufferBinding index_binding = {
        .buffer = mesh->index_buffer,
        .offset = 0,
    };
    SDL_BindGPUIndexBuffer(render_pass, &index_binding, SDL_GPU_INDEXELEMENTSIZE_32BIT);

    const SDL_GPUTextureSamplerBinding sampler_binding = {
        .texture = atlas->texture,
        .sampler = atlas->sampler,
    };
    SDL_BindGPUFragmentSamplers(render_pass, 0, &sampler_binding, 1);

    SDL_DrawGPUIndexedPrimitives(render_pass, mesh->index_count, 1, 0, 0, 0);
    SDL_EndGPURenderPass(render_pass);
}

static void gpu_atlas_destroy(struct gpu_context *ctx, struct gpu_atlas *atlas)
{
    assert(ctx != nullptr);
    assert(atlas != nullptr);

    if (atlas->sampler != nullptr) {
        assert(ctx->device != nullptr);
        SDL_ReleaseGPUSampler(ctx->device, atlas->sampler);
        atlas->sampler = nullptr;
    }

    if (atlas->texture != nullptr) {
        assert(ctx->device != nullptr);
        SDL_ReleaseGPUTexture(ctx->device, atlas->texture);
        atlas->texture = nullptr;
    }
}

static bool gpu_atlas_create(
    struct gpu_context *ctx,
    struct gpu_atlas *atlas,
    const uint8_t *pixels_rgba8,
    uint32_t width_px,
    uint32_t height_px)
{
    assert(ctx != nullptr && ctx->device != nullptr);
    assert(atlas != nullptr);
    assert(atlas->texture == nullptr && atlas->sampler == nullptr);
    assert(pixels_rgba8 != nullptr && width_px > 0 && height_px > 0);

    atlas->texture = SDL_CreateGPUTexture(
        ctx->device,
        &(SDL_GPUTextureCreateInfo){
            .type = SDL_GPU_TEXTURETYPE_2D,
            .format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM,
            .usage = SDL_GPU_TEXTUREUSAGE_SAMPLER,
            .width = width_px,
            .height = height_px,
            .layer_count_or_depth = 1,
            .num_levels = 1,
            .sample_count = SDL_GPU_SAMPLECOUNT_1,
        });

    atlas->sampler = SDL_CreateGPUSampler(
        ctx->device,
        &(SDL_GPUSamplerCreateInfo){
            .min_filter = SDL_GPU_FILTER_NEAREST,
            .mag_filter = SDL_GPU_FILTER_NEAREST,
            .mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST,
            .address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
            .address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
            .address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
        });

    if (atlas->texture == nullptr || atlas->sampler == nullptr) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "Failed to create GPU atlas/sampler: %s",
            SDL_GetError());
        gpu_atlas_destroy(ctx, atlas);
        return false;
    }

    const uint32_t image_bytes = width_px * height_px * 4u;
    SDL_GPUTransferBuffer *transfer_buffer = SDL_CreateGPUTransferBuffer(
        ctx->device,
        &(SDL_GPUTransferBufferCreateInfo){
            .usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD,
            .size = image_bytes,
        });
    if (transfer_buffer == nullptr) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_CreateGPUTransferBuffer (atlas) failed: %s",
            SDL_GetError());
        gpu_atlas_destroy(ctx, atlas);
        return false;
    }

    void *mapped = SDL_MapGPUTransferBuffer(ctx->device, transfer_buffer, false);
    if (mapped == nullptr) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_MapGPUTransferBuffer (atlas) failed: %s",
            SDL_GetError());
        SDL_ReleaseGPUTransferBuffer(ctx->device, transfer_buffer);
        gpu_atlas_destroy(ctx, atlas);
        return false;
    }

    memcpy(mapped, pixels_rgba8, image_bytes);
    SDL_UnmapGPUTransferBuffer(ctx->device, transfer_buffer);

    SDL_GPUCommandBuffer *upload_cmd = SDL_AcquireGPUCommandBuffer(ctx->device);
    if (upload_cmd == nullptr) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_AcquireGPUCommandBuffer (atlas) failed: %s",
            SDL_GetError());
        SDL_ReleaseGPUTransferBuffer(ctx->device, transfer_buffer);
        gpu_atlas_destroy(ctx, atlas);
        return false;
    }

    SDL_GPUCopyPass *copy_pass = SDL_BeginGPUCopyPass(upload_cmd);
    assert(copy_pass != nullptr);

    SDL_UploadToGPUTexture(
        copy_pass,
        &(SDL_GPUTextureTransferInfo){
            .transfer_buffer = transfer_buffer,
            .offset = 0,
            .pixels_per_row = width_px,
            .rows_per_layer = height_px,
        },
        &(SDL_GPUTextureRegion){
            .texture = atlas->texture,
            .w = width_px,
            .h = height_px,
            .d = 1,
        },
        false);

    SDL_EndGPUCopyPass(copy_pass);
    SDL_ReleaseGPUTransferBuffer(ctx->device, transfer_buffer);

    if (!SDL_SubmitGPUCommandBuffer(upload_cmd)) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_SubmitGPUCommandBuffer (atlas) failed: %s",
            SDL_GetError());
        gpu_atlas_destroy(ctx, atlas);
        return false;
    }

    return true;
}

static void gpu_mesh_destroy(struct gpu_context *ctx, struct gpu_mesh *mesh)
{
    assert(ctx != nullptr);
    assert(mesh != nullptr);

    if (mesh->index_buffer != nullptr) {
        assert(ctx->device != nullptr);
        SDL_ReleaseGPUBuffer(ctx->device, mesh->index_buffer);
        mesh->index_buffer = nullptr;
    }

    if (mesh->vertex_buffer != nullptr) {
        assert(ctx->device != nullptr);
        SDL_ReleaseGPUBuffer(ctx->device, mesh->vertex_buffer);
        mesh->vertex_buffer = nullptr;
    }

    mesh->index_count = 0;
}

static bool gpu_mesh_create(
    struct gpu_context *ctx,
    struct gpu_mesh *mesh,
    const struct voxel_vertex *vertices,
    uint32_t vertex_count,
    const uint32_t *indices,
    uint32_t index_count)
{
    assert(ctx != nullptr && ctx->device != nullptr);
    assert(mesh != nullptr);
    assert(mesh->vertex_buffer == nullptr && mesh->index_buffer == nullptr);
    assert(vertices != nullptr && vertex_count > 0);
    assert(indices != nullptr && index_count > 0);

    const uint32_t vertex_bytes = vertex_count * (uint32_t)sizeof(struct voxel_vertex);
    const uint32_t index_bytes = index_count * (uint32_t)sizeof(uint32_t);
    const uint32_t total_bytes = vertex_bytes + index_bytes;

    mesh->vertex_buffer = SDL_CreateGPUBuffer(
        ctx->device,
        &(SDL_GPUBufferCreateInfo){
            .usage = SDL_GPU_BUFFERUSAGE_VERTEX,
            .size = vertex_bytes,
        });
    mesh->index_buffer = SDL_CreateGPUBuffer(
        ctx->device,
        &(SDL_GPUBufferCreateInfo){
            .usage = SDL_GPU_BUFFERUSAGE_INDEX,
            .size = index_bytes,
        });

    if (mesh->vertex_buffer == nullptr || mesh->index_buffer == nullptr) {
        SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "SDL_CreateGPUBuffer failed: %s", SDL_GetError());
        gpu_mesh_destroy(ctx, mesh);
        return false;
    }

    SDL_GPUTransferBuffer *transfer_buffer = SDL_CreateGPUTransferBuffer(
        ctx->device,
        &(SDL_GPUTransferBufferCreateInfo){
            .usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD,
            .size = total_bytes,
        });
    if (transfer_buffer == nullptr) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_CreateGPUTransferBuffer failed: %s",
            SDL_GetError());
        gpu_mesh_destroy(ctx, mesh);
        return false;
    }

    uint8_t *mapped = SDL_MapGPUTransferBuffer(ctx->device, transfer_buffer, false);
    if (mapped == nullptr) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_MapGPUTransferBuffer failed: %s",
            SDL_GetError());
        SDL_ReleaseGPUTransferBuffer(ctx->device, transfer_buffer);
        gpu_mesh_destroy(ctx, mesh);
        return false;
    }

    memcpy(mapped, vertices, vertex_bytes);
    memcpy(mapped + vertex_bytes, indices, index_bytes);
    SDL_UnmapGPUTransferBuffer(ctx->device, transfer_buffer);

    SDL_GPUCommandBuffer *upload_cmd = SDL_AcquireGPUCommandBuffer(ctx->device);
    if (upload_cmd == nullptr) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_AcquireGPUCommandBuffer failed: %s",
            SDL_GetError());
        SDL_ReleaseGPUTransferBuffer(ctx->device, transfer_buffer);
        gpu_mesh_destroy(ctx, mesh);
        return false;
    }

    SDL_GPUCopyPass *copy_pass = SDL_BeginGPUCopyPass(upload_cmd);
    assert(copy_pass != nullptr);

    SDL_UploadToGPUBuffer(
        copy_pass,
        &(SDL_GPUTransferBufferLocation){
            .transfer_buffer = transfer_buffer,
            .offset = 0,
        },
        &(SDL_GPUBufferRegion){
            .buffer = mesh->vertex_buffer,
            .offset = 0,
            .size = vertex_bytes,
        },
        false);

    SDL_UploadToGPUBuffer(
        copy_pass,
        &(SDL_GPUTransferBufferLocation){
            .transfer_buffer = transfer_buffer,
            .offset = vertex_bytes,
        },
        &(SDL_GPUBufferRegion){
            .buffer = mesh->index_buffer,
            .offset = 0,
            .size = index_bytes,
        },
        false);

    SDL_EndGPUCopyPass(copy_pass);
    SDL_ReleaseGPUTransferBuffer(ctx->device, transfer_buffer);

    if (!SDL_SubmitGPUCommandBuffer(upload_cmd)) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_SubmitGPUCommandBuffer (upload) failed: %s",
            SDL_GetError());
        gpu_mesh_destroy(ctx, mesh);
        return false;
    }

    mesh->index_count = index_count;
    return true;
}

static void gpu_context_destroy(struct gpu_context *ctx)
{
    assert(ctx != nullptr);

    if (ctx->device != nullptr) {
        SDL_WaitForGPUIdle(ctx->device);
    }

    if (ctx->depth_texture != nullptr) {
        assert(ctx->device != nullptr);
        SDL_ReleaseGPUTexture(ctx->device, ctx->depth_texture);
        ctx->depth_texture = nullptr;
    }

    if (ctx->pipeline != nullptr) {
        assert(ctx->device != nullptr);
        SDL_ReleaseGPUGraphicsPipeline(ctx->device, ctx->pipeline);
        ctx->pipeline = nullptr;
    }

    if (ctx->is_window_claimed) {
        assert(ctx->device != nullptr && ctx->window != nullptr);
        SDL_ReleaseWindowFromGPUDevice(ctx->device, ctx->window);
        ctx->is_window_claimed = false;
    }

    if (ctx->device != nullptr) {
        SDL_DestroyGPUDevice(ctx->device);
        ctx->device = nullptr;
    }

    if (ctx->window != nullptr) {
        SDL_SetWindowRelativeMouseMode(ctx->window, false);
        SDL_DestroyWindow(ctx->window);
        ctx->window = nullptr;
    }

    if (ctx->is_sdl_video_initialized) {
        SDL_Quit();
        ctx->is_sdl_video_initialized = false;
    }
}

static bool gpu_context_create(
    struct gpu_context *ctx,
    const char *title_utf8,
    int32_t width_px,
    int32_t height_px)
{
    assert(ctx != nullptr);
    assert(title_utf8 != nullptr);
    assert(width_px > 0 && height_px > 0);
    assert(!ctx->is_sdl_video_initialized);
    assert(ctx->window == nullptr && ctx->device == nullptr);

    SDL_SetAppMetadata(title_utf8, "0.3.0", "dev.voxel.engine");

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "SDL_Init failed: %s", SDL_GetError());
        gpu_context_destroy(ctx);
        return false;
    }
    ctx->is_sdl_video_initialized = true;

    constexpr SDL_WindowFlags window_flags =
        SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;

    ctx->window = SDL_CreateWindow(title_utf8, width_px, height_px, window_flags);
    if (ctx->window == nullptr) {
        SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "SDL_CreateWindow failed: %s", SDL_GetError());
        gpu_context_destroy(ctx);
        return false;
    }

    ctx->device = SDL_CreateGPUDevice(
        SDL_GPU_SHADERFORMAT_SPIRV,
        is_gpu_debug_enabled,
        "vulkan");
    if (ctx->device == nullptr) {
        SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "SDL_CreateGPUDevice failed: %s", SDL_GetError());
        gpu_context_destroy(ctx);
        return false;
    }

    if (!SDL_ClaimWindowForGPUDevice(ctx->device, ctx->window)) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_ClaimWindowForGPUDevice failed: %s",
            SDL_GetError());
        gpu_context_destroy(ctx);
        return false;
    }
    ctx->is_window_claimed = true;

    ctx->depth_format = choose_depth_format(ctx->device);
    if (ctx->depth_format == SDL_GPU_TEXTUREFORMAT_INVALID) {
        SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "No supported depth texture format found");
        gpu_context_destroy(ctx);
        return false;
    }

    ctx->pipeline = create_voxel_pipeline(ctx->device, ctx->window, ctx->depth_format);
    if (ctx->pipeline == nullptr) {
        gpu_context_destroy(ctx);
        return false;
    }

    int pixel_w = 0;
    int pixel_h = 0;
    if (!SDL_GetWindowSizeInPixels(ctx->window, &pixel_w, &pixel_h)) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_GetWindowSizeInPixels failed: %s",
            SDL_GetError());
        gpu_context_destroy(ctx);
        return false;
    }
    assert(pixel_w > 0 && pixel_h > 0);
    ctx->viewport_width_px = (uint32_t)pixel_w;
    ctx->viewport_height_px = (uint32_t)pixel_h;

    if (!SDL_SetWindowRelativeMouseMode(ctx->window, true)) {
        SDL_LogWarn(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_SetWindowRelativeMouseMode failed: %s",
            SDL_GetError());
    }

    return true;
}

static void platform_set_mouse_capture(
    struct gpu_context *ctx,
    struct platform_input *input,
    bool captured)
{
    assert(ctx != nullptr && ctx->window != nullptr);
    assert(input != nullptr);

    if (SDL_SetWindowRelativeMouseMode(ctx->window, captured)) {
        input->is_mouse_captured = captured;
    }
}

static void platform_poll_input(struct gpu_context *ctx, struct platform_input *input)
{
    assert(ctx != nullptr && ctx->is_sdl_video_initialized && ctx->window != nullptr);
    assert(input != nullptr);

    input->mouse_delta_x_px = 0.0f;
    input->mouse_delta_y_px = 0.0f;

    SDL_Event event = {};
    while (SDL_PollEvent(&event)) {
        switch (event.type) {
            case SDL_EVENT_QUIT:
            case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                input->should_quit = true;
                break;

            case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
                if (event.window.data1 > 0 && event.window.data2 > 0) {
                    ctx->viewport_width_px = (uint32_t)event.window.data1;
                    ctx->viewport_height_px = (uint32_t)event.window.data2;
                }
                break;

            case SDL_EVENT_WINDOW_FOCUS_LOST:
                input->is_forward_down = false;
                input->is_backward_down = false;
                input->is_left_down = false;
                input->is_right_down = false;
                input->is_up_down = false;
                input->is_down_down = false;
                input->is_sprint_down = false;
                platform_set_mouse_capture(ctx, input, false);
                break;

            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                if (event.button.button == SDL_BUTTON_LEFT && !input->is_mouse_captured) {
                    platform_set_mouse_capture(ctx, input, true);
                }
                break;

            case SDL_EVENT_MOUSE_MOTION:
                if (input->is_mouse_captured) {
                    input->mouse_delta_x_px += event.motion.xrel;
                    input->mouse_delta_y_px += event.motion.yrel;
                }
                break;

            case SDL_EVENT_KEY_DOWN:
            case SDL_EVENT_KEY_UP: {
                if (event.key.repeat) {
                    break;
                }
                const bool is_down = (event.type == SDL_EVENT_KEY_DOWN);
                switch (event.key.scancode) {
                    case SDL_SCANCODE_W:      input->is_forward_down = is_down;  break;
                    case SDL_SCANCODE_S:      input->is_backward_down = is_down; break;
                    case SDL_SCANCODE_A:      input->is_left_down = is_down;     break;
                    case SDL_SCANCODE_D:      input->is_right_down = is_down;    break;
                    case SDL_SCANCODE_SPACE:  input->is_up_down = is_down;       break;
                    case SDL_SCANCODE_LSHIFT: input->is_down_down = is_down;     break;
                    case SDL_SCANCODE_LCTRL:  input->is_sprint_down = is_down;   break;
                    case SDL_SCANCODE_TAB:
                        if (is_down) {
                            platform_set_mouse_capture(ctx, input, !input->is_mouse_captured);
                        }
                        break;
                    case SDL_SCANCODE_ESCAPE:
                        if (is_down) {
                            input->should_quit = true;
                        }
                        break;
                    default:
                        break;
                }
                break;
            }

            default:
                break;
        }
    }
}

static float gpu_get_aspect_ratio(const struct gpu_context *ctx)
{
    assert(ctx != nullptr);
    assert(ctx->viewport_width_px > 0 && ctx->viewport_height_px > 0);
    return (float)ctx->viewport_width_px / (float)ctx->viewport_height_px;
}

static bool gpu_render_mesh_frame(
    struct gpu_context *ctx,
    SDL_FColor clear_color_rgba,
    struct mat4 mvp_matrix,
    const struct gpu_atlas *atlas,
    const struct gpu_mesh *mesh)
{
    assert(ctx != nullptr && ctx->device != nullptr && ctx->window != nullptr);
    assert(ctx->pipeline != nullptr && ctx->is_window_claimed);
    assert(atlas != nullptr && mesh != nullptr);

    SDL_GPUCommandBuffer *command_buffer = SDL_AcquireGPUCommandBuffer(ctx->device);
    if (command_buffer == nullptr) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_AcquireGPUCommandBuffer failed: %s",
            SDL_GetError());
        return false;
    }

    SDL_GPUTexture *swapchain_texture = nullptr;
    uint32_t swapchain_width_px = 0;
    uint32_t swapchain_height_px = 0;

    if (!SDL_WaitAndAcquireGPUSwapchainTexture(
            command_buffer,
            ctx->window,
            &swapchain_texture,
            &swapchain_width_px,
            &swapchain_height_px)) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_WaitAndAcquireGPUSwapchainTexture failed: %s",
            SDL_GetError());
        SDL_CancelGPUCommandBuffer(command_buffer);
        return false;
    }

    if (swapchain_texture != nullptr) {
        assert(swapchain_width_px > 0 && swapchain_height_px > 0);
        if (!gpu_ensure_depth_texture(ctx, swapchain_width_px, swapchain_height_px)) {
            SDL_CancelGPUCommandBuffer(command_buffer);
            return false;
        }

        SDL_PushGPUVertexUniformData(command_buffer, 0, &mvp_matrix, sizeof(mvp_matrix));
        encode_mesh_render_pass(
            command_buffer,
            ctx->pipeline,
            swapchain_texture,
            ctx->depth_texture,
            clear_color_rgba,
            atlas,
            mesh);
    }

    if (!SDL_SubmitGPUCommandBuffer(command_buffer)) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_SubmitGPUCommandBuffer failed: %s",
            SDL_GetError());
        return false;
    }

    return true;
}

// ============================================================================
// Voxel World & Meshing Layer
// ============================================================================

enum block_id : uint8_t {
    BLOCK_AIR = 0,
    BLOCK_GRASS = 1,
    BLOCK_DIRT = 2,
    BLOCK_STONE = 3,
    BLOCK_COUNT,
};

enum face_dir : uint8_t {
    FACE_POS_Z = 0,
    FACE_NEG_Z = 1,
    FACE_POS_X = 2,
    FACE_NEG_X = 3,
    FACE_POS_Y = 4,
    FACE_NEG_Y = 5,
    FACE_COUNT,
};

enum atlas_tile : uint8_t {
    TILE_GRASS_TOP = 0,
    TILE_GRASS_SIDE = 1,
    TILE_DIRT = 2,
    TILE_STONE = 3,
};

struct voxel_chunk {
    enum block_id blocks[chunk_volume_blocks];
};

static uint32_t hash_u32(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static void write_atlas_pixel(
    uint8_t *pixels_rgba8,
    uint32_t x_px,
    uint32_t y_px,
    uint8_t r,
    uint8_t g,
    uint8_t b)
{
    assert(x_px < atlas_width_px && y_px < atlas_height_px);
    const size_t idx = ((size_t)y_px * atlas_width_px + x_px) * 4u;
    pixels_rgba8[idx + 0] = r;
    pixels_rgba8[idx + 1] = g;
    pixels_rgba8[idx + 2] = b;
    pixels_rgba8[idx + 3] = 255;
}

static void generate_voxel_atlas_rgba8(uint8_t *out_pixels_rgba8, size_t buffer_bytes)
{
    assert(out_pixels_rgba8 != nullptr);
    assert(buffer_bytes == (size_t)atlas_width_px * atlas_height_px * 4u);

    for (uint32_t y = 0; y < atlas_tile_size_px; ++y) {
        for (uint32_t x = 0; x < atlas_tile_size_px; ++x) {
            const uint32_t n = hash_u32(x * 1973u + y * 9277u + 1337u) & 31u;
            const int32_t jitter = (int32_t)n - 16;

            // Tile 0: Grass top
            write_atlas_pixel(
                out_pixels_rgba8,
                TILE_GRASS_TOP * atlas_tile_size_px + x,
                y,
                (uint8_t)(72 + jitter / 2),
                (uint8_t)(168 + jitter),
                (uint8_t)(58 + jitter / 2));

            // Tile 1: Grass side (top 4 px grass overhang + dirt below)
            const bool is_grass_lip = (y < 3u) || (y == 3u && ((x * 5u + 1u) % 3u == 0u));
            if (is_grass_lip) {
                write_atlas_pixel(
                    out_pixels_rgba8,
                    TILE_GRASS_SIDE * atlas_tile_size_px + x,
                    y,
                    (uint8_t)(72 + jitter / 2),
                    (uint8_t)(164 + jitter),
                    (uint8_t)(56 + jitter / 2));
            } else {
                write_atlas_pixel(
                    out_pixels_rgba8,
                    TILE_GRASS_SIDE * atlas_tile_size_px + x,
                    y,
                    (uint8_t)(124 + jitter),
                    (uint8_t)(86 + jitter / 2),
                    (uint8_t)(54 + jitter / 2));
            }

            // Tile 2: Dirt
            write_atlas_pixel(
                out_pixels_rgba8,
                TILE_DIRT * atlas_tile_size_px + x,
                y,
                (uint8_t)(124 + jitter),
                (uint8_t)(86 + jitter / 2),
                (uint8_t)(54 + jitter / 2));

            // Tile 3: Stone
            const uint8_t stone_val = (uint8_t)(128 + jitter);
            write_atlas_pixel(
                out_pixels_rgba8,
                TILE_STONE * atlas_tile_size_px + x,
                y,
                stone_val,
                stone_val,
                (uint8_t)(stone_val + 4));
        }
    }
}

static size_t chunk_index(int32_t x, int32_t y, int32_t z)
{
    assert(x >= 0 && x < chunk_size_x);
    assert(y >= 0 && y < chunk_size_y);
    assert(z >= 0 && z < chunk_size_z);
    return (size_t)((y * chunk_size_z + z) * chunk_size_x + x);
}

static enum block_id chunk_get_block(const struct voxel_chunk *chunk, int32_t x, int32_t y, int32_t z)
{
    assert(chunk != nullptr);
    if (x < 0 || x >= chunk_size_x ||
        y < 0 || y >= chunk_size_y ||
        z < 0 || z >= chunk_size_z) {
        return BLOCK_AIR;
    }
    return chunk->blocks[chunk_index(x, y, z)];
}

static void chunk_generate_terrain(struct voxel_chunk *chunk)
{
    assert(chunk != nullptr);
    memset(chunk, 0, sizeof(*chunk));

    for (int32_t z = 0; z < chunk_size_z; ++z) {
        for (int32_t x = 0; x < chunk_size_x; ++x) {
            const float wave_a = sinf((float)x * 0.22f) * 1.8f;
            const float wave_b = cosf((float)z * 0.20f) * 1.8f;
            const float wave_c = sinf((float)(x + z) * 0.14f) * 1.2f;
            int32_t surface_y = 5 + (int32_t)lroundf(wave_a + wave_b + wave_c);

            if (surface_y < 1) {
                surface_y = 1;
            }
            if (surface_y >= chunk_size_y - 1) {
                surface_y = chunk_size_y - 2;
            }

            for (int32_t y = 0; y <= surface_y; ++y) {
                enum block_id block = BLOCK_STONE;
                if (y == surface_y) {
                    block = BLOCK_GRASS;
                } else if (y >= surface_y - 2) {
                    block = BLOCK_DIRT;
                }
                chunk->blocks[chunk_index(x, y, z)] = block;
            }
        }
    }
}

static void emit_voxel_face(
    struct voxel_vertex *vertices,
    uint32_t *vertex_count,
    uint32_t *indices,
    uint32_t *index_count,
    int32_t bx,
    int32_t by,
    int32_t bz,
    enum face_dir dir,
    enum atlas_tile tile)
{
    // Outward CCW quad offsets per face direction [face][corner][xyz].
    constexpr float face_corners[FACE_COUNT][4][3] = {
        // FACE_POS_Z (+Z)
        { { 0.0f, 0.0f, 1.0f }, { 1.0f, 0.0f, 1.0f }, { 1.0f, 1.0f, 1.0f }, { 0.0f, 1.0f, 1.0f } },
        // FACE_NEG_Z (-Z)
        { { 1.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f }, { 1.0f, 1.0f, 0.0f } },
        // FACE_POS_X (+X)
        { { 1.0f, 0.0f, 1.0f }, { 1.0f, 0.0f, 0.0f }, { 1.0f, 1.0f, 0.0f }, { 1.0f, 1.0f, 1.0f } },
        // FACE_NEG_X (-X)
        { { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f }, { 0.0f, 1.0f, 1.0f }, { 0.0f, 1.0f, 0.0f } },
        // FACE_POS_Y (+Y)
        { { 0.0f, 1.0f, 1.0f }, { 1.0f, 1.0f, 1.0f }, { 1.0f, 1.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } },
        // FACE_NEG_Y (-Y)
        { { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 1.0f } },
    };

    constexpr float face_shades[FACE_COUNT] = {
        0.78f, // +Z
        0.78f, // -Z
        0.88f, // +X
        0.88f, // -X
        1.00f, // +Y
        0.55f, // -Y
    };

    constexpr float uv_inset = 0.001f;
    const float tile_u_step = 1.0f / (float)atlas_tile_count;
    const float u0 = (float)tile * tile_u_step + uv_inset;
    const float u1 = (float)(tile + 1u) * tile_u_step - uv_inset;
    constexpr float v0 = 0.0f + uv_inset;
    constexpr float v1 = 1.0f - uv_inset;

    const float corner_uv[4][2] = {
        { u0, v1 },
        { u1, v1 },
        { u1, v0 },
        { u0, v0 },
    };

    const uint32_t base_vertex = *vertex_count;
    const float fx = (float)bx;
    const float fy = (float)by;
    const float fz = (float)bz;
    const float shade = face_shades[dir];

    for (uint32_t i = 0; i < 4; ++i) {
        vertices[base_vertex + i] = (struct voxel_vertex){
            .position_m = {
                fx + face_corners[dir][i][0],
                fy + face_corners[dir][i][1],
                fz + face_corners[dir][i][2],
            },
            .uv = { corner_uv[i][0], corner_uv[i][1] },
            .shade = shade,
        };
    }

    const uint32_t base_index = *index_count;
    indices[base_index + 0] = base_vertex + 0;
    indices[base_index + 1] = base_vertex + 1;
    indices[base_index + 2] = base_vertex + 2;
    indices[base_index + 3] = base_vertex + 0;
    indices[base_index + 4] = base_vertex + 2;
    indices[base_index + 5] = base_vertex + 3;

    *vertex_count += 4;
    *index_count += 6;
}

static bool chunk_upload_mesh(
    struct gpu_context *gpu,
    struct gpu_mesh *out_mesh,
    const struct voxel_chunk *chunk)
{
    assert(gpu != nullptr && out_mesh != nullptr && chunk != nullptr);

    constexpr int32_t neighbor_offsets[FACE_COUNT][3] = {
        {  0,  0,  1 }, // FACE_POS_Z
        {  0,  0, -1 }, // FACE_NEG_Z
        {  1,  0,  0 }, // FACE_POS_X
        { -1,  0,  0 }, // FACE_NEG_X
        {  0,  1,  0 }, // FACE_POS_Y
        {  0, -1,  0 }, // FACE_NEG_Y
    };

    constexpr enum atlas_tile block_face_tiles[BLOCK_COUNT][FACE_COUNT] = {
        [BLOCK_AIR] = { 0 },
        [BLOCK_GRASS] = {
            TILE_GRASS_SIDE, TILE_GRASS_SIDE,
            TILE_GRASS_SIDE, TILE_GRASS_SIDE,
            TILE_GRASS_TOP,  TILE_DIRT,
        },
        [BLOCK_DIRT] = {
            TILE_DIRT, TILE_DIRT, TILE_DIRT, TILE_DIRT, TILE_DIRT, TILE_DIRT,
        },
        [BLOCK_STONE] = {
            TILE_STONE, TILE_STONE, TILE_STONE, TILE_STONE, TILE_STONE, TILE_STONE,
        },
    };

    // Upper bound on visible faces in a single chunk (checkerboard bound <= 3 * volume + surface).
    const uint32_t max_faces = (uint32_t)chunk_volume_blocks * 6u;
    const uint32_t max_vertices = max_faces * 4u;
    const uint32_t max_indices = max_faces * 6u;

    struct voxel_vertex *vertices = SDL_malloc((size_t)max_vertices * sizeof(*vertices));
    uint32_t *indices = SDL_malloc((size_t)max_indices * sizeof(*indices));
    if (vertices == nullptr || indices == nullptr) {
        SDL_free(vertices);
        SDL_free(indices);
        return false;
    }

    uint32_t vertex_count = 0;
    uint32_t index_count = 0;

    for (int32_t y = 0; y < chunk_size_y; ++y) {
        for (int32_t z = 0; z < chunk_size_z; ++z) {
            for (int32_t x = 0; x < chunk_size_x; ++x) {
                const enum block_id block = chunk_get_block(chunk, x, y, z);
                if (block == BLOCK_AIR) {
                    continue;
                }

                for (uint8_t dir = 0; dir < FACE_COUNT; ++dir) {
                    const int32_t nx = x + neighbor_offsets[dir][0];
                    const int32_t ny = y + neighbor_offsets[dir][1];
                    const int32_t nz = z + neighbor_offsets[dir][2];

                    if (chunk_get_block(chunk, nx, ny, nz) == BLOCK_AIR) {
                        assert(vertex_count + 4 <= max_vertices);
                        assert(index_count + 6 <= max_indices);
                        emit_voxel_face(
                            vertices,
                            &vertex_count,
                            indices,
                            &index_count,
                            x,
                            y,
                            z,
                            (enum face_dir)dir,
                            block_face_tiles[block][dir]);
                    }
                }
            }
        }
    }

    SDL_Log("Chunk meshed: %u vertices, %u indices (%u quads)",
            vertex_count,
            index_count,
            index_count / 6u);

    const bool uploaded = gpu_mesh_create(
        gpu,
        out_mesh,
        vertices,
        vertex_count,
        indices,
        index_count);

    SDL_free(vertices);
    SDL_free(indices);
    return uploaded;
}

// ============================================================================
// Higher Layer: First-Person Camera & Application Loop
// ============================================================================

struct player_camera {
    struct vec3 position_m;
    float yaw_rad;
    float pitch_rad;
};

static void camera_update(
    struct player_camera *cam,
    const struct platform_input *input,
    float dt_sec)
{
    assert(cam != nullptr && input != nullptr);
    assert(dt_sec >= 0.0f);

    cam->yaw_rad += input->mouse_delta_x_px * camera_mouse_sensitivity_rad_per_px;
    cam->pitch_rad -= input->mouse_delta_y_px * camera_mouse_sensitivity_rad_per_px;

    if (cam->pitch_rad > camera_pitch_limit_rad) {
        cam->pitch_rad = camera_pitch_limit_rad;
    }
    if (cam->pitch_rad < -camera_pitch_limit_rad) {
        cam->pitch_rad = -camera_pitch_limit_rad;
    }

    const float cos_yaw = cosf(cam->yaw_rad);
    const float sin_yaw = sinf(cam->yaw_rad);

    // Horizontal movement vectors aligned with camera yaw.
    const struct vec3 forward_xz = { sin_yaw, 0.0f, -cos_yaw };
    const struct vec3 right_xz = { cos_yaw, 0.0f, sin_yaw };

    struct vec3 move_dir = {};
    if (input->is_forward_down)  { move_dir = vec3_add(move_dir, forward_xz); }
    if (input->is_backward_down) { move_dir = vec3_sub(move_dir, forward_xz); }
    if (input->is_right_down)    { move_dir = vec3_add(move_dir, right_xz); }
    if (input->is_left_down)     { move_dir = vec3_sub(move_dir, right_xz); }
    if (input->is_up_down)       { move_dir.y += 1.0f; }
    if (input->is_down_down)     { move_dir.y -= 1.0f; }

    if (vec3_dot(move_dir, move_dir) > 1e-6f) {
        const float speed_mps = input->is_sprint_down
            ? camera_move_speed_mps * camera_sprint_multiplier
            : camera_move_speed_mps;
        const struct vec3 velocity_mps = vec3_scale(vec3_normalize(move_dir), speed_mps);
        cam->position_m = vec3_add(cam->position_m, vec3_scale(velocity_mps, dt_sec));
    }
}

static struct mat4 camera_compute_view_proj(
    const struct player_camera *cam,
    float aspect_ratio)
{
    assert(cam != nullptr);
    assert(camera_near_m > 0.0f && camera_far_m > camera_near_m);

    const float cos_pitch = cosf(cam->pitch_rad);
    const struct vec3 forward = {
        cos_pitch * sinf(cam->yaw_rad),
        sinf(cam->pitch_rad),
        -cos_pitch * cosf(cam->yaw_rad),
    };
    const struct vec3 world_up = { 0.0f, 1.0f, 0.0f };
    const struct vec3 target_m = vec3_add(cam->position_m, forward);

    const struct mat4 view = mat4_look_at(cam->position_m, target_m, world_up);
    const struct mat4 proj = mat4_perspective_zo(
        camera_fov_y_rad,
        aspect_ratio,
        camera_near_m,
        camera_far_m);
    return mat4_multiply(proj, view);
}

int main(void)
{
    struct gpu_context gpu = {};
    if (!gpu_context_create(
            &gpu,
            window_title_utf8,
            window_width_px_initial,
            window_height_px_initial)) {
        return 1;
    }

    uint8_t atlas_pixels[atlas_width_px * atlas_height_px * 4u] = {};
    generate_voxel_atlas_rgba8(atlas_pixels, sizeof(atlas_pixels));

    struct gpu_atlas atlas = {};
    if (!gpu_atlas_create(&gpu, &atlas, atlas_pixels, atlas_width_px, atlas_height_px)) {
        gpu_context_destroy(&gpu);
        return 1;
    }

    struct voxel_chunk chunk = {};
    chunk_generate_terrain(&chunk);

    struct gpu_mesh chunk_mesh = {};
    if (!chunk_upload_mesh(&gpu, &chunk_mesh, &chunk)) {
        gpu_atlas_destroy(&gpu, &atlas);
        gpu_context_destroy(&gpu);
        return 1;
    }

    struct platform_input input = {
        .is_mouse_captured = true,
    };

    struct player_camera camera = {
        .position_m = { 16.0f, 11.0f, 38.0f },
        .yaw_rad = 0.0f,
        .pitch_rad = -0.25f,
    };

    uint64_t prev_ticks_ns = SDL_GetTicksNS();
    int exit_code = 0;

    while (!input.should_quit) {
        const uint64_t now_ticks_ns = SDL_GetTicksNS();
        float dt_sec = (float)((double)(now_ticks_ns - prev_ticks_ns) * 1e-9);
        prev_ticks_ns = now_ticks_ns;
        if (dt_sec > 0.1f) {
            dt_sec = 0.1f;
        }

        platform_poll_input(&gpu, &input);
        if (input.should_quit) {
            continue;
        }

        camera_update(&camera, &input, dt_sec);
        const struct mat4 mvp_matrix = camera_compute_view_proj(
            &camera,
            gpu_get_aspect_ratio(&gpu));

        if (!gpu_render_mesh_frame(&gpu, sky_clear_color_rgba, mvp_matrix, &atlas, &chunk_mesh)) {
            exit_code = 1;
            input.should_quit = true;
        }
    }

    SDL_WaitForGPUIdle(gpu.device);
    gpu_mesh_destroy(&gpu, &chunk_mesh);
    gpu_atlas_destroy(&gpu, &atlas);
    gpu_context_destroy(&gpu);
    return exit_code;
}
