# ZUI 语音互转原生库。
# 这个目录会被云编译流程复制到 sherpa-onnx v2.0.2 源码树的 zui-speech/ 下，
# 并在根 CMakeLists.txt 末尾追加 add_subdirectory(zui-speech)。
# 因此这里直接使用 sherpa-onnx 自己的目标 sherpa-onnx-c-api（静态库，已把 onnxruntime 一并静态链接进来）。
#
# 结果：只产出一个独立的动态库
#   Windows  zui_speech.dll   （静态 CRT，不需要装 VC++ 运行库；不带 onnxruntime.dll，因此不会与图片文字识别用的 onnxruntime.dll 冲突）
#   Android  libzui_speech.so （只依赖系统库，不带 libonnxruntime.so / libc++_shared.so）
add_library(zui_speech SHARED zui_speech.c)

target_include_directories(zui_speech PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(zui_speech PRIVATE sherpa-onnx-c-api)

# 被链接进来的是 C++ 静态库，必须用 C++ 链接器收尾
set_target_properties(zui_speech PROPERTIES
  LINKER_LANGUAGE CXX
  C_VISIBILITY_PRESET hidden
  POSITION_INDEPENDENT_CODE ON)

if(NOT WIN32)
  # 只导出 zui_* 这些接口，sherpa / onnxruntime 的符号全部藏起来，避免和同进程里的其他库互相干扰
  target_link_options(zui_speech PRIVATE -Wl,--exclude-libs,ALL)
endif()

if(ANDROID)
  target_link_libraries(zui_speech PRIVATE log android)
  target_link_options(zui_speech PRIVATE -Wl,--gc-sections)
  # 16 KB 页对齐：Android 15 起部分新手机使用 16 KB 内存页，不对齐的库会装不上或加载失败；对齐后旧手机也照常能用
  target_link_options(zui_speech PRIVATE -Wl,-z,max-page-size=16384)
endif()

install(TARGETS zui_speech RUNTIME DESTINATION bin LIBRARY DESTINATION lib)
