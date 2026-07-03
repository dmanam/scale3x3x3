{
  description = "scale3x3x3 - 3D scale3x antialiasing for animated WebP";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAllSystems = f:
        nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs:
        let
          python = pkgs.python3.withPackages (ps: with ps; [
            pillow    # animated WebP read/write (built against libwebp with anim support)
            numpy     # array manipulation for the scaling kernel
          ]);
        in
        {
          default = pkgs.mkShell {
            packages = [
              python
              pkgs.libwebp   # provides webpmux/anim_dump/img2webp CLI tools for inspection
            ];
          };
        });
    };
}
