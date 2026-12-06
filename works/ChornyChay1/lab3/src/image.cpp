#include "image.h"

#include <limits>

#include "lodepng.h"

namespace {

void CheckRead(unsigned error, const std::string& path) {
  if (error != 0) {
    throw InputError(path + ": " + lodepng_error_text(error));
  }
}

std::vector<std::uint8_t> ToGray(const std::vector<std::uint8_t>& rgb) {
  std::vector<std::uint8_t> gray(rgb.size() / 3);
  for (std::size_t i = 0; i < gray.size(); ++i) {
    const int r = rgb[3 * i];
    const int g = rgb[3 * i + 1];
    const int b = rgb[3 * i + 2];
    gray[i] = (299 * r + 587 * g + 114 * b + 500) / 1000;
  }
  return gray;
}

}  // namespace

Image ReadGrayPng(const std::string& path) {
  std::vector<unsigned char> encoded;
  CheckRead(lodepng::load_file(encoded, path), path);
  lodepng::State state;
  unsigned width = 0;
  unsigned height = 0;
  CheckRead(
      lodepng_inspect(&width, &height, &state, encoded.data(), encoded.size()),
      path);
  const auto color = state.info_png.color.colortype;
  if (state.info_png.color.bitdepth != 8 ||
      (color != LCT_GREY && color != LCT_RGB)) {
    throw InputError("Expected 8-bit grayscale or RGB PNG");
  }
  constexpr unsigned kMaxDimension = std::numeric_limits<int>::max() - 64;
  if (width == 0 || height == 0 || width > kMaxDimension ||
      height > kMaxDimension) {
    throw InputError("Invalid PNG dimensions");
  }
  state.info_raw.colortype = color;
  state.info_raw.bitdepth = 8;
  const int image_width = width;
  const int image_height = height;
  Image image{image_width, image_height, {}};
  CheckRead(lodepng::decode(image.pixels, width, height, state, encoded), path);
  if (state.info_png.color.key_defined) {
    throw InputError("PNG transparency is not supported");
  }
  if (color == LCT_RGB) {
    image.pixels = ToGray(image.pixels);
  }
  return image;
}

void WriteGrayPng(const std::string& path, const Image& image) {
  lodepng::State state;
  state.encoder.auto_convert = 0;
  state.info_raw.colortype = LCT_GREY;
  state.info_raw.bitdepth = 8;
  state.info_png.color.colortype = LCT_GREY;
  state.info_png.color.bitdepth = 8;

  std::vector<unsigned char> encoded;
  unsigned error =
      lodepng::encode(encoded, image.pixels, image.width, image.height, state);
  if (error == 0) {
    error = lodepng::save_file(encoded, path);
  }
  if (error != 0) {
    throw std::runtime_error(path + ": " + lodepng_error_text(error));
  }
}
