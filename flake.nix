{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        buildInputs = with pkgs; [
          wget
          curl
          git
          unzip
          which
          jq

          python311
          uv
          jdk17

          gcc
          cmake
          gnumake

          blas
          lapack
          pkg-config

          texlive.combined.scheme-full
        ];

        shellHook = ''
          export LD_LIBRARY_PATH="${
            pkgs.lib.makeLibraryPath [
              pkgs.stdenv.cc.cc.lib
              pkgs.zlib
            ]
          }:/run/opengl-driver/lib:$LD_LIBRARY_PATH"

          unset PS1
        '';
      };
    };
}
