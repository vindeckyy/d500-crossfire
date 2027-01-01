{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  name = "d500-crossfire";
  nativeBuildInputs = with pkgs; [
    cmake
    pkg-config
    python3
    git
    shaderc
    glslang
    vulkan-tools
  ];
  buildInputs = with pkgs; [
    libdrm
    vulkan-headers
    vulkan-loader
    xorg.libxcb
    xorg.libX11
    wayland
  ];
}
