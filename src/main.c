#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stddef.h>

#include <SDL3/SDL.h>
#include <SDL3/SDL_gpu.h>

// ============================================================================
// Configuration
// ============================================================================

constexpr int32_t window_width_px_initial = 1280;
constexpr int32_t window_height_px_initial = 720;
constexpr char window_title_utf8[] = "Voxel Engine - Stage 2";

constexpr SDL_FColor sky_clear_color_rgba = {
    .r = 0.39f,
    .g = 0.58f,
    .b = 0.93f,
    .a = 1.00f,
};

constexpr float camera_fov_y_rad = 60.0f * (3.1415926535f / 180.0f);
constexpr float camera_near_m = 0.1f;
constexpr float camera_far_m = 100.0f;

#ifdef NDEBUG
constexpr bool is_gpu_debug_enabled = false;
#else
constexpr bool is_gpu_debug_enabled = true;
#endif

static_assert(window_width_px_initial > 0);
static_assert(window_height_px_initial > 0);
// static_assert(camera_near_m > 0.0f && camera_far_m > camera_near_m);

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

static struct vec3 vec3_sub(struct vec3 a, struct vec3 b)
{
    return (struct vec3){ a.x - b.x, a.y - b.y, a.z - b.z };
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
    return (struct vec3){ v.x * inv_len, v.y * inv_len, v.z * inv_len };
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
    assert(fov_y_rad > 0.0f && fov_y_rad < 3.14159265f);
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

static struct mat4 mat4_rotate_y(float angle_rad)
{
    const float c = cosf(angle_rad);
    const float s = sinf(angle_rad);

    struct mat4 out = {};
    out.m[0 * 4 + 0] = c;
    out.m[0 * 4 + 2] = -s;
    out.m[1 * 4 + 1] = 1.0f;
    out.m[2 * 4 + 0] = s;
    out.m[2 * 4 + 2] = c;
    out.m[3 * 4 + 3] = 1.0f;
    return out;
}

static struct mat4 mat4_rotate_x(float angle_rad)
{
    const float c = cosf(angle_rad);
    const float s = sinf(angle_rad);

    struct mat4 out = {};
    out.m[0 * 4 + 0] = 1.0f;
    out.m[1 * 4 + 1] = c;
    out.m[1 * 4 + 2] = s;
    out.m[2 * 4 + 1] = -s;
    out.m[2 * 4 + 2] = c;
    out.m[3 * 4 + 3] = 1.0f;
    return out;
}

// ============================================================================
// Shared Vertex Format
// ============================================================================

struct voxel_vertex {
    float position_m[3];
    float color_rgb[3];
};

static_assert(sizeof(struct voxel_vertex) == 6 * sizeof(float));

// ============================================================================
// Lower Layer: Platform & GPU Renderer
// ============================================================================

struct gpu_mesh {
    SDL_GPUBuffer *vertex_buffer;
    SDL_GPUBuffer *index_buffer;
    uint32_t index_count;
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
        "cube.vert.spv",
        SDL_GPU_SHADERSTAGE_VERTEX,
        1);
    if (vertex_shader == nullptr) {
        return nullptr;
    }

    SDL_GPUShader *fragment_shader = load_spirv_shader(
        device,
        "cube.frag.spv",
        SDL_GPU_SHADERSTAGE_FRAGMENT,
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
            .format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3,
            .offset = offsetof(struct voxel_vertex, color_rgb),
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

    // Pipelines retain the compiled shader modules; the shader handles are no longer needed.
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
    const struct gpu_mesh *mesh)
{
    assert(command_buffer != nullptr);
    assert(pipeline != nullptr);
    assert(swapchain_texture != nullptr);
    assert(depth_texture != nullptr);
    assert(mesh != nullptr);
    assert(mesh->vertex_buffer != nullptr);
    assert(mesh->index_buffer != nullptr);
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
    SDL_BindGPUIndexBuffer(render_pass, &index_binding, SDL_GPU_INDEXELEMENTSIZE_16BIT);

    SDL_DrawGPUIndexedPrimitives(render_pass, mesh->index_count, 1, 0, 0, 0);
    SDL_EndGPURenderPass(render_pass);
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
    const uint16_t *indices,
    uint32_t index_count)
{
    assert(ctx != nullptr);
    assert(ctx->device != nullptr);
    assert(mesh != nullptr);
    assert(mesh->vertex_buffer == nullptr);
    assert(mesh->index_buffer == nullptr);
    assert(vertices != nullptr && vertex_count > 0);
    assert(indices != nullptr && index_count > 0);

    const uint32_t vertex_bytes = vertex_count * (uint32_t)sizeof(struct voxel_vertex);
    const uint32_t index_bytes = index_count * (uint32_t)sizeof(uint16_t);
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
        assert(ctx->device != nullptr);
        assert(ctx->window != nullptr);
        SDL_ReleaseWindowFromGPUDevice(ctx->device, ctx->window);
        ctx->is_window_claimed = false;
    }

    if (ctx->device != nullptr) {
        SDL_DestroyGPUDevice(ctx->device);
        ctx->device = nullptr;
    }

    if (ctx->window != nullptr) {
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
    assert(ctx->window == nullptr);
    assert(ctx->device == nullptr);

    SDL_SetAppMetadata(title_utf8, "0.2.0", "dev.voxel.engine");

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

    return true;
}

static bool gpu_poll_should_quit(struct gpu_context *ctx)
{
    assert(ctx != nullptr);
    assert(ctx->is_sdl_video_initialized);
    assert(ctx->window != nullptr);

    SDL_Event event = {};
    while (SDL_PollEvent(&event)) {
        switch (event.type) {
            case SDL_EVENT_QUIT:
            case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                return true;

            case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
                if (event.window.data1 > 0 && event.window.data2 > 0) {
                    ctx->viewport_width_px = (uint32_t)event.window.data1;
                    ctx->viewport_height_px = (uint32_t)event.window.data2;
                }
                break;

            case SDL_EVENT_KEY_DOWN:
                if (event.key.key == SDLK_ESCAPE) {
                    return true;
                }
                break;

            default:
                break;
        }
    }

    return false;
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
    const struct gpu_mesh *mesh)
{
    assert(ctx != nullptr);
    assert(ctx->device != nullptr);
    assert(ctx->window != nullptr);
    assert(ctx->pipeline != nullptr);
    assert(ctx->is_window_claimed);
    assert(mesh != nullptr);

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
// Higher Layer: Voxel Cube Scene & Main Loop
// ============================================================================

// Unit cube centered at origin, CCW winding when viewed from outside.
constexpr struct voxel_vertex unit_cube_vertices[] = {
    // +Z front (grass-side green/brown)
    { { -0.5f, -0.5f,  0.5f }, { 0.45f, 0.30f, 0.18f } },
    { {  0.5f, -0.5f,  0.5f }, { 0.45f, 0.30f, 0.18f } },
    { {  0.5f,  0.5f,  0.5f }, { 0.30f, 0.72f, 0.25f } },
    { { -0.5f,  0.5f,  0.5f }, { 0.30f, 0.72f, 0.25f } },
    // -Z back
    { {  0.5f, -0.5f, -0.5f }, { 0.36f, 0.24f, 0.14f } },
    { { -0.5f, -0.5f, -0.5f }, { 0.36f, 0.24f, 0.14f } },
    { { -0.5f,  0.5f, -0.5f }, { 0.24f, 0.58f, 0.20f } },
    { {  0.5f,  0.5f, -0.5f }, { 0.24f, 0.58f, 0.20f } },
    // +X right
    { {  0.5f, -0.5f,  0.5f }, { 0.40f, 0.27f, 0.16f } },
    { {  0.5f, -0.5f, -0.5f }, { 0.40f, 0.27f, 0.16f } },
    { {  0.5f,  0.5f, -0.5f }, { 0.27f, 0.65f, 0.22f } },
    { {  0.5f,  0.5f,  0.5f }, { 0.27f, 0.65f, 0.22f } },
    // -X left
    { { -0.5f, -0.5f, -0.5f }, { 0.38f, 0.25f, 0.15f } },
    { { -0.5f, -0.5f,  0.5f }, { 0.38f, 0.25f, 0.15f } },
    { { -0.5f,  0.5f,  0.5f }, { 0.25f, 0.62f, 0.21f } },
    { { -0.5f,  0.5f, -0.5f }, { 0.25f, 0.62f, 0.21f } },
    // +Y top (bright grass)
    { { -0.5f,  0.5f,  0.5f }, { 0.36f, 0.82f, 0.30f } },
    { {  0.5f,  0.5f,  0.5f }, { 0.36f, 0.82f, 0.30f } },
    { {  0.5f,  0.5f, -0.5f }, { 0.36f, 0.82f, 0.30f } },
    { { -0.5f,  0.5f, -0.5f }, { 0.36f, 0.82f, 0.30f } },
    // -Y bottom (dirt)
    { { -0.5f, -0.5f, -0.5f }, { 0.28f, 0.18f, 0.10f } },
    { {  0.5f, -0.5f, -0.5f }, { 0.28f, 0.18f, 0.10f } },
    { {  0.5f, -0.5f,  0.5f }, { 0.28f, 0.18f, 0.10f } },
    { { -0.5f, -0.5f,  0.5f }, { 0.28f, 0.18f, 0.10f } },
};

constexpr uint16_t unit_cube_indices[] = {
     0,  1,  2,  0,  2,  3,
     4,  5,  6,  4,  6,  7,
     8,  9, 10,  8, 10, 11,
    12, 13, 14, 12, 14, 15,
    16, 17, 18, 16, 18, 19,
    20, 21, 22, 20, 22, 23,
};

static_assert(SDL_arraysize(unit_cube_vertices) == 24);
static_assert(SDL_arraysize(unit_cube_indices) == 36);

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

    struct gpu_mesh cube_mesh = {};
    if (!gpu_mesh_create(
            &gpu,
            &cube_mesh,
            unit_cube_vertices,
            SDL_arraysize(unit_cube_vertices),
            unit_cube_indices,
            SDL_arraysize(unit_cube_indices))) {
        gpu_context_destroy(&gpu);
        return 1;
    }

    const uint64_t start_ticks_ns = SDL_GetTicksNS();
    const struct vec3 camera_eye_m = { 0.0f, 1.2f, 2.6f };
    const struct vec3 camera_target_m = { 0.0f, 0.0f, 0.0f };
    const struct vec3 world_up = { 0.0f, 1.0f, 0.0f };
    const struct mat4 view_matrix = mat4_look_at(camera_eye_m, camera_target_m, world_up);

    int exit_code = 0;
    bool is_running = true;

    while (is_running) {
        if (gpu_poll_should_quit(&gpu)) {
            is_running = false;
            continue;
        }

        const float elapsed_sec = (float)((double)(SDL_GetTicksNS() - start_ticks_ns) * 1e-9);
        const struct mat4 model_matrix = mat4_multiply(
            mat4_rotate_y(elapsed_sec * 1.1f),
            mat4_rotate_x(elapsed_sec * 0.6f));
        const struct mat4 proj_matrix = mat4_perspective_zo(
            camera_fov_y_rad,
            gpu_get_aspect_ratio(&gpu),
            camera_near_m,
            camera_far_m);
        const struct mat4 mvp_matrix = mat4_multiply(
            proj_matrix,
            mat4_multiply(view_matrix, model_matrix));

        if (!gpu_render_mesh_frame(&gpu, sky_clear_color_rgba, mvp_matrix, &cube_mesh)) {
            exit_code = 1;
            is_running = false;
        }
    }

    SDL_WaitForGPUIdle(gpu.device);
    gpu_mesh_destroy(&gpu, &cube_mesh);
    gpu_context_destroy(&gpu);
    return exit_code;
}
