#include <assert.h>
#include <stdint.h>

#include <SDL3/SDL.h>
#include <SDL3/SDL_gpu.h>

constexpr int32_t window_width_px_initial = 1280;
constexpr int32_t window_height_px_initial = 720;
constexpr char window_title_utf8[] = "Voxels!";

constexpr SDL_FColor sky_clear_color_rgba = {
    .r = 0.39f,
    .g = 0.58f,
    .b = 0.93f,
    .a = 1.00f,
};

#ifdef NDEBUG
constexpr bool is_gpu_debug_enabled = false;
#else
constexpr bool is_gpu_debug_enabled = true;
#endif

static_assert(window_width_px_initial > 0);
static_assert(window_height_px_initial > 0);
static_assert(sizeof(SDL_FColor) == 4 * sizeof(float));

struct platform_context {
    SDL_Window *window;
    SDL_GPUDevice *gpu_device;
    bool is_sdl_video_initialized;
    bool is_window_claimed;
};

static void encode_swapchain_clear_pass(
    SDL_GPUCommandBuffer *command_buffer,
    SDL_GPUTexture *swapchain_texture,
    SDL_FColor clear_color_rgba)
{
    assert(command_buffer != nullptr);
    assert(swapchain_texture != nullptr);
    assert(clear_color_rgba.r >= 0.0f && clear_color_rgba.r <= 1.0f);
    assert(clear_color_rgba.g >= 0.0f && clear_color_rgba.g <= 1.0f);
    assert(clear_color_rgba.b >= 0.0f && clear_color_rgba.b <= 1.0f);
    assert(clear_color_rgba.a >= 0.0f && clear_color_rgba.a <= 1.0f);

    SDL_GPUColorTargetInfo color_target_info = {
        .texture = swapchain_texture,
        .clear_color = clear_color_rgba,
        .load_op = SDL_GPU_LOADOP_CLEAR,
        .store_op = SDL_GPU_STOREOP_STORE,
    };

    SDL_GPURenderPass *render_pass = SDL_BeginGPURenderPass(
        command_buffer,
        &color_target_info,
        1,
        nullptr);
    assert(render_pass != nullptr);

    SDL_EndGPURenderPass(render_pass);
}

static void platform_destroy(struct platform_context *ctx)
{
    assert(ctx != nullptr);

    if (ctx->gpu_device != nullptr) {
        SDL_WaitForGPUIdle(ctx->gpu_device);
    }

    if (ctx->is_window_claimed) {
        assert(ctx->gpu_device != nullptr);
        assert(ctx->window != nullptr);
        SDL_ReleaseWindowFromGPUDevice(ctx->gpu_device, ctx->window);
        ctx->is_window_claimed = false;
    }

    if (ctx->gpu_device != nullptr) {
        SDL_DestroyGPUDevice(ctx->gpu_device);
        ctx->gpu_device = nullptr;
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

static bool platform_create(
    struct platform_context *ctx,
    const char *title_utf8,
    int32_t width_px,
    int32_t height_px)
{
    assert(ctx != nullptr);
    assert(title_utf8 != nullptr);
    assert(width_px > 0);
    assert(height_px > 0);
    assert(!ctx->is_sdl_video_initialized);
    assert(ctx->window == nullptr);
    assert(ctx->gpu_device == nullptr);
    assert(!ctx->is_window_claimed);

    SDL_SetAppMetadata(title_utf8, "0.1.0", "dev.voxel.engine");

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "SDL_Init failed: %s", SDL_GetError());
        platform_destroy(ctx);
        return false;
    }
    ctx->is_sdl_video_initialized = true;

    constexpr SDL_WindowFlags window_flags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;

    ctx->window = SDL_CreateWindow(title_utf8, width_px, height_px, window_flags);
    if (ctx->window == nullptr) {
        SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "SDL_CreateWindow failed: %s", SDL_GetError());
        platform_destroy(ctx);
        return false;
    }

    // Explicitly require the Vulkan backend with SPIR-V shader support.
    ctx->gpu_device = SDL_CreateGPUDevice(
        SDL_GPU_SHADERFORMAT_SPIRV,
        is_gpu_debug_enabled,
        "vulkan");
    if (ctx->gpu_device == nullptr) {
        SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "SDL_CreateGPUDevice failed: %s", SDL_GetError());
        platform_destroy(ctx);
        return false;
    }

    if (!SDL_ClaimWindowForGPUDevice(ctx->gpu_device, ctx->window)) {
        SDL_LogError(
            SDL_LOG_CATEGORY_APPLICATION,
            "SDL_ClaimWindowForGPUDevice failed: %s",
            SDL_GetError());
        platform_destroy(ctx);
        return false;
    }
    ctx->is_window_claimed = true;

    const char *driver_name = SDL_GetGPUDeviceDriver(ctx->gpu_device);
    assert(driver_name != nullptr);
    SDL_Log("GPU driver active: %s (debug=%s)", driver_name, is_gpu_debug_enabled ? "on" : "off");

    return true;
}

static bool platform_poll_should_quit(const struct platform_context *ctx)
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

static bool platform_render_clear_frame(
    struct platform_context *ctx,
    SDL_FColor clear_color_rgba)
{
    assert(ctx != nullptr);
    assert(ctx->gpu_device != nullptr);
    assert(ctx->window != nullptr);
    assert(ctx->is_window_claimed);

    SDL_GPUCommandBuffer *command_buffer = SDL_AcquireGPUCommandBuffer(ctx->gpu_device);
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
        assert(swapchain_width_px > 0);
        assert(swapchain_height_px > 0);
        encode_swapchain_clear_pass(command_buffer, swapchain_texture, clear_color_rgba);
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

int main(void)
{
    struct platform_context platform = {};

    if (!platform_create(&platform, window_title_utf8, window_width_px_initial, window_height_px_initial)) {
        return 1;
    }

    int exit_code = 0;
    bool is_running = true;

    while (is_running) {
        if (platform_poll_should_quit(&platform)) {
            is_running = false;
            continue;
        }

        if (!platform_render_clear_frame(&platform, sky_clear_color_rgba)) {
            exit_code = 1;
            is_running = false;
        }
    }

    platform_destroy(&platform);
    return exit_code;
}
