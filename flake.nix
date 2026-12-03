{
  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = {
    nixpkgs,
    flake-utils,
    rust-overlay,
    ...
  }:
    flake-utils.lib.eachSystem ["x86_64-linux"] (system: let
      pkgs = import nixpkgs {
        inherit system;
        overlays = [rust-overlay.overlays.default];
      };

      rust = pkgs.rust-bin.stable."1.95.0".default.override {
        extensions = ["rust-src" "rust-analyzer"];
        targets = ["x86_64-unknown-linux-gnu" "x86_64-pc-windows-msvc"];
      };

      # The launcher's default Proton (PINNED_PROTON in project_tuxbox/host.py).
      # nixpkgs' proton-ge-bin follows its own release schedule, so pin the
      # upstream release archive here and keep both versions in sync.
      proton-ge = pkgs.fetchzip {
        name = "GE-Proton11-15";
        url = "https://github.com/GloriousEggroll/proton-ge-custom/releases/download/GE-Proton11-15/GE-Proton11-15-x86_64.tar.gz";
        hash = "sha256-JB9T6eHdrsDPg91IoAdQ9OHpRzGLRj/rSwBkUOF5miw=";
      };

      # Microsoft's Linux DXC release instead of nixpkgs' directx-shader-compiler,
      # which tracks the 1.10 preview and ships no headers. Shader preparation
      # builds its DXC helper (project_tuxbox/persistent_dxc.py) only against a
      # whole release with include/ and lib/ beside bin/, checked with 1.9.2609.
      dxc = pkgs.stdenv.mkDerivation {
        pname = "dxc";
        version = "1.9.2609";
        src = pkgs.fetchzip {
          url = "https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.9.2609/linux_dxc_2026_09_28.x86_x64.tar.gz";
          hash = "sha256-GLRJF9V+1lDN4aWGwsw8/XONDn8ulXi4k3+WuiAECIk=";
          stripRoot = false;
        };
        nativeBuildInputs = [pkgs.autoPatchelfHook];
        buildInputs = [pkgs.stdenv.cc.cc.lib pkgs.zlib];
        installPhase = ''
          mkdir -p "$out"
          cp -r bin include lib LICENSE-* "$out"/
        '';
      };

      tools = with pkgs; [
        # Languages
        rust
        (python312.withPackages (ps: [ps.pefile]))

        # Windows PE toolchain (clang-cl is only in the unwrapped package)
        llvmPackages.clang-unwrapped
        llvmPackages.lld
        llvmPackages.llvm
        cargo-xwin
        dxc

        # Launcher and GPU checks
        umu-launcher
        bubblewrap
        xvfb-run
        xwayland
        mangohud
        zenity
        vulkan-tools
      ];

      # The isolated GPU checks start Proton's Wine directly, without umu's runtime
      fhs = pkgs.buildFHSEnv {
        name = "tuxbox-fhs";
        targetPkgs = _: tools ++ [pkgs.stdenv.cc];
        # Proton's 64-bit and 32-bit Wine
        multiArch = true;
        multiPkgs = p:
          with p; [
            alsa-lib
            fontconfig
            freetype
            gnutls
            libGL
            libpulseaudio
            libx11
            libxcb
            libxcomposite
            libxcursor
            libxext
            libxfixes
            libxi
            libxinerama
            libxkbcommon
            libxrandr
            libxrender
            libxxf86vm
            lz4
            systemd
            vulkan-loader
            wayland
            zlib
          ];
        profile = ''
          export VULKAN_HEADERS_INCLUDE=${pkgs.vulkan-headers}/include
          # The checks mount an empty /tmp, so nix develop's TMPDIR would not exist
          export TMPDIR=/tmp TMP=/tmp TEMP=/tmp
          # 32-bit preloads such as Steam's extest fail in 64-bit processes
          unset LD_PRELOAD
        '';
        runScript = "env";
      };
    in {
      packages.proton-ge = proton-ge;
      packages.dxc = dxc;

      devShells.default = pkgs.mkShell {
        packages = tools ++ [fhs];
        buildInputs = [pkgs.lz4];

        # Python loads these through ctypes
        LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [pkgs.lz4 pkgs.libx11];
        VULKAN_HEADERS_INCLUDE = "${pkgs.vulkan-headers}/include";

        PROTONPATH = proton-ge;
      };
    });
}
