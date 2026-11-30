#!/bin/bash
set -euo pipefail
CFLAGS="-std=c23 -Wall -Wextra -Wpedantic"

SDL_PKGS="sdl3 sdl3-image sdl3-ttf sdl3-mixer sdl3-net"
SDL_CFLAGS=$(pkg-config --cflags $SDL_PKGS)
SDL_LIBS=$(pkg-config --libs $SDL_PKGS)

set -x
clang -o main ./src/main.c $CFLAGS $SDL_CFLAGS $SDL_LIBS
