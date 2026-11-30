#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

struct ggml_tensor;

class llama_io_write_i {
public:
    llama_io_write_i() = default;
    virtual ~llama_io_write_i() = default;

    virtual void write(const void * src, size_t size) = 0;
    virtual void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    virtual bool layout_only() const { return false; }

    // bytes written so far
    virtual size_t n_bytes() = 0;

    // the tensor writes until set_deferrable(false) read data that the next ubatch does not change (the KV cells of a
    // sequence), so an asynchronous writer may complete them after the state call returns
    virtual void set_deferrable(bool) {}

    // whether the deferrable writes in progress complete after the state call returns; the memory then pins the cells
    // they read and hands the unpin to the writer, called once the reads are done (at once by a writer that does not defer)
    virtual bool defers() const { return false; }
    virtual void add_unpin(std::function<void()> unpin) { unpin(); }

    // the state call failed: nothing collected so far is written
    virtual void discard() {}

    void write_string(const std::string & str);
};

class llama_io_read_i {
public:
    llama_io_read_i() = default;
    virtual ~llama_io_read_i() = default;

    virtual void read(void * dst, size_t size) = 0;
    virtual void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // drop tensor data that has been read but not yet applied (e.g. when a restore fails)
    virtual void discard() {}

    // bytes read so far
    virtual size_t n_bytes() = 0;

    void read_string(std::string & str);
};
