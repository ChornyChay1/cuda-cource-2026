#ifndef SOBEL_IMAGE_H_
#define SOBEL_IMAGE_H_

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

class InputError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct Image {
  int width;
  int height;
  std::vector<std::uint8_t> pixels;
};

Image ReadGrayPng(const std::string& path);
void WriteGrayPng(const std::string& path, const Image& image);

#endif  // SOBEL_IMAGE_H_
