#!/bin/bash
set -euo pipefail
CFLAGS="-std=c23 -Wall -Wextra -Wpedantic -Og -g3 -lm"

SDL_PKGS="sdl3 sdl3-image sdl3-ttf sdl3-mixer sdl3-net"
SDL_CFLAGS=$(pkg-config --cflags $SDL_PKGS)
SDL_LIBS=$(pkg-config --libs $SDL_PKGS)

mkdir -p build

set -x
glslc -fshader-stage=vertex shaders/voxel.vert.glsl -o build/voxel.vert.spv
glslc -fshader-stage=fragment shaders/voxel.frag.glsl -o build/voxel.frag.spv
clang -o ./build/voxel ./src/main.c $CFLAGS $SDL_CFLAGS $SDL_LIBS
