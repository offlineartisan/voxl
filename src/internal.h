#ifndef VOXL_INTERNAL_H
#define VOXL_INTERNAL_H

#include <cstdint>

#include "voxl.h"

// An octree node.
struct vx_node {
    uint32_t child_pointers[8];
    uint8_t valid_masks;
    uint8_t leaf_mask;

    uint16_t padding;
};

// An octree leaf (a voxel).
struct vx_voxel {
    int8_t normals[3];

    uint8_t colors[4];

    // TODO: This padding causes a lot of wasted memory.
    int8_t padding;
    uint32_t padding2[7];
};

struct vx_render_context {
    struct vx_octree *octree;
    struct vx_camera *camera;

    uint32_t *buffer;

    int current_row;
};

struct vx_image {
    int width;
    int height;

    // 8 bit per channel RGBA pixel information.
    unsigned char *data;
};

// Return the largest argument.
float vx_max(float a, float b, float c);

// Return the smallest argument.
float vx_min(float a, float b, float c);

// Expand the lower 21 bits of v to 63 bits with two zero bits between each bit
// (3D Morton Z-order bit dilation).
static inline uint64_t vx_expand2_u64(uint32_t v) {
    uint64_t x = (uint64_t) (v & 0x1FFFFFu);
    x = (x | (x << 32)) & 0x001F00000000FFFFULL;
    x = (x | (x << 16)) & 0x001F0000FF0000FFULL;
    x = (x | (x << 8)) & 0x100F00F00F00F00FULL;
    x = (x | (x << 4)) & 0x10C30C30C30C30C3ULL;
    x = (x | (x << 2)) & 0x1249249249249249ULL;
    return x;
}

// Quantize a coordinate to its exact `detail`-bit strict-midpoint index
// matching binary subdivision with `coord > mid_point` for 1 <= detail <= 21.
static inline uint32_t vx_quantize_axis_gt(float v, uint32_t max_val, float scale) {
    if (!(v > 0.0f))
        return 0u;
    float s = v * scale;
    if (s >= scale)
        return max_val;
    uint32_t fl = (uint32_t) s;
    return (s > (float) fl) ? fl : (fl > 0u ? fl - 1u : 0u);
}

// Interleave x (bit 0), y (bit 1), z (bit 2) per octree level into a 63-bit Morton path.
static inline uint64_t vx_morton_path_64(float x, float y, float z, int detail) {
    uint32_t max_val = (1u << detail) - 1u;
    float scale = (float) (1u << detail);
    uint32_t ix = vx_quantize_axis_gt(x, max_val, scale);
    uint32_t iy = vx_quantize_axis_gt(y, max_val, scale);
    uint32_t iz = vx_quantize_axis_gt(z, max_val, scale);
    return (vx_expand2_u64(iz) << 2) | (vx_expand2_u64(iy) << 1) | vx_expand2_u64(ix);
}

// Render the row in the context. This function is thread safe.
void *vx_render_row(void *render_context);

// Append nodes and/or voxels to the octree and return pointer to it.
uint32_t vx_append_to_octree(struct vx_octree *octree, void *data, int size);

// Returns the specified voxel, and creates it if it doesn't exist.
struct vx_voxel *vx_get_octree_voxel(struct vx_octree *octree, float x, float y, float z, int detail);

// Get the parent of the node or voxel that is or would have been at the specified position.
void vx_get_parent(
        struct vx_octree *octree, struct vx_node **parent, int *index, float x, float y, float z, int detail);

// Load an image. Only supports PNG RGBA images with a bit depth of 8 at the moment.
vx_error vx_load_image(char *file_name, struct vx_image *image);

#endif
