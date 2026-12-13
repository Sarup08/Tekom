class Tekom < Formula
  desc "C++17 LLM inference engine with CPU, CUDA, and Metal backends"
  homepage "https://github.com/Sarup08/Tekom"
  url "https://github.com/Sarup08/Tekom/archive/refs/tags/v0.1.0.tar.gz"
  # TODO(release): fill at release time — after the v0.1.0 tag is pushed,
  # `brew install --build-from-source` (or `brew fetch`) prints the real
  # checksum on mismatch; paste it here. Until then use --HEAD below.
  sha256 "0000000000000000000000000000000000000000000000000000000000000000"
  license "Apache-2.0"
  head "https://github.com/Sarup08/Tekom.git", branch: "main"

  depends_on "cmake" => :build

  def install
    # std_cmake_args carries the Release type + install prefix; the
    # build installs ONLY the run_server target (which pulls the unified
    # tekom library as a dependency) — the 101 test binaries and examples
    # are not part of the user-facing product.
    system "cmake", "-S", ".", "-B", "build", *std_cmake_args
    system "cmake", "--build", "build", "--target", "run_server",
           "--parallel", (ENV["HOMEBREW_MAKE_JOBS"] || "4")
    system "cmake", "--install", "build", "--prefix", prefix
  end

  test do
    assert_match "Usage:", shell_output("#{bin}/run_server --help")
  end
end
