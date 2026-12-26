#define _USE_MATH_DEFINES

#include <cstring>
#include <cmath>
#include <pthread.h>
#include <cstdlib>

#include <hwy/highway.h>

#include "internal.h"
#include "voxl.h"

HWY_BEFORE_NAMESPACE();

hwy::HWY_NAMESPACE::ScalableTag<float> df;
using VecF = hwy::HWY_NAMESPACE::Vec<decltype(df)>;
using MaskF = hwy::HWY_NAMESPACE::Mask<decltype(df)>;

// How many threads to use when rendering a frame.
const int RENDERING_THREADS = 8;

// The maximum level of detail level for any octree.
const int MAX_DETAIL_LEVEL = 20;

float vx_max(float a, float b, float c) {
    return a > b ? (a > c ? a : c) : (b > c ? b : c);
}

float vx_min(float a, float b, float c) {
    return a < b ? (a < c ? a : c) : (b < c ? b : c);
}

void vx_init_octree(struct vx_octree *octree) {
    octree->allocated_size = 128;
    octree->root = (vx_node *) malloc(octree->allocated_size * sizeof(struct vx_node));
    octree->size = 1;
    octree->model_count = 0;
    octree->root->leaf_mask = 0;
    octree->root->valid_masks = 0;
}

uint32_t vx_ray_cast(const struct vx_octree *octree,
                     float ox, float oy, float oz,
                     float dx, float dy, float dz) {
    const struct vx_node * const root = octree->root;
    float bx = 0.0f, by = 0.0f, bz = 0.0f;
    float half_size = 0.5f;

    const uint8_t sign_x = dx >= 0.0f ? 1u : 0u;
    const uint8_t sign_y = dy >= 0.0f ? 1u : 0u;
    const uint8_t sign_z = dz >= 0.0f ? 1u : 0u;
    const uint8_t ray_sign_bits = (uint8_t) (sign_x | (sign_y << 1) | (sign_z << 2));

    uint8_t oct = (uint8_t) ((ox > 0.5f ? 1u : 0u) |
                             (oy > 0.5f ? 2u : 0u) |
                             (oz > 0.5f ? 4u : 0u));

    // The potential X, Y and Z-planes that the ray will collide with next.
    float px = ((oct & 1u) ? half_size : 0.0f) + (sign_x ? half_size : 0.0f);
    float py = ((oct & 2u) ? half_size : 0.0f) + (sign_y ? half_size : 0.0f);
    float pz = ((oct & 4u) ? half_size : 0.0f) + (sign_z ? half_size : 0.0f);

    // Stacks to keep track of nodes during traversal of the octree.
    const struct vx_node *node_stack[MAX_DETAIL_LEVEL];
    uint8_t octant_stack[MAX_DETAIL_LEVEL];
    int stack_pos = 0;

    node_stack[0] = root;
    octant_stack[0] = oct;

    while (stack_pos >= 0) {
        const struct vx_node *cur = node_stack[stack_pos];
        const uint8_t oct_cur = octant_stack[stack_pos];
        const uint8_t oct_bit = (uint8_t) (1u << oct_cur);

        // Have we reached a child?
        if (cur->valid_masks & oct_bit) {
            const uint32_t child_idx = cur->child_pointers[oct_cur];
            // Is this child a voxel?
            if (cur->leaf_mask & oct_bit) {
                const struct vx_voxel *voxel = (const struct vx_voxel *) &root[child_idx];

                // The direction of the directional light source.
                static constexpr float light[3] = {-0.039030f, -0.866792f, 0.497139f};

                float brightness = acosf(
                        (voxel->normals[0] / 128.0f) * light[0] +
                        (voxel->normals[1] / 128.0f) * light[1] +
                        (voxel->normals[2] / 128.0f) * light[2]) / M_PI;

                unsigned int c1 = (unsigned int) (voxel->colors[1] * brightness);
                unsigned int c0 = (unsigned int) (voxel->colors[0] * brightness);
                return (c1 << 16) | (c1 << 8) | c0;
            }

            // This was a node, push it to the stack.
            ++stack_pos;
            node_stack[stack_pos] = &root[child_idx];

            bx += (oct_cur & 1u) ? half_size : 0.0f;
            by += (oct_cur & 2u) ? half_size : 0.0f;
            bz += (oct_cur & 4u) ? half_size : 0.0f;

            half_size *= 0.5f;

            uint8_t next_oct = (uint8_t) ((ox > bx + half_size ? 1u : 0u) |
                                          (oy > by + half_size ? 2u : 0u) |
                                          (oz > bz + half_size ? 4u : 0u));
            octant_stack[stack_pos] = next_oct;

            px = ((next_oct & 1u) ? half_size : 0.0f) + (sign_x ? half_size : 0.0f) + bx;
            py = ((next_oct & 2u) ? half_size : 0.0f) + (sign_y ? half_size : 0.0f) + by;
            pz = ((next_oct & 4u) ? half_size : 0.0f) + (sign_z ? half_size : 0.0f) + bz;

            continue;
        }

        // Calculate intersection t values.
        const float tx = (px - ox) / dx;
        const float ty = (py - oy) / dy;
        const float tz = (pz - oz) / dz;

        // What plane will the ray intersect with first?
        int intersection_plane;
        float t_hit;
        if (tx < ty) {
            if (tx < tz) {
                intersection_plane = 0;
                t_hit = tx;
            } else {
                intersection_plane = 2;
                t_hit = tz;
            }
        } else {
            if (ty < tz) {
                intersection_plane = 1;
                t_hit = ty;
            } else {
                intersection_plane = 2;
                t_hit = tz;
            }
        }

        const uint8_t dir_sign = (uint8_t) ((ray_sign_bits >> intersection_plane) & 1u);

        ox += t_hit * dx;
        oy += t_hit * dy;
        oz += t_hit * dz;

        // Check if the ray left the node.
        if (((oct_cur >> intersection_plane) & 1u) == dir_sign) {
            // Pop all nodes that the ray left.
            do {
                --stack_pos;
                if (stack_pos < 0)
                    return 0xFF000000;

                half_size *= 2.0f;

                uint8_t parent_oct = octant_stack[stack_pos];
                bx -= (parent_oct & 1u) ? half_size : 0.0f;
                by -= (parent_oct & 2u) ? half_size : 0.0f;
                bz -= (parent_oct & 4u) ? half_size : 0.0f;
            } while (((octant_stack[stack_pos] >> intersection_plane) & 1u) == dir_sign);

            // Update octant.
            uint8_t updated_oct = (uint8_t) ((octant_stack[stack_pos] & ~(1u << intersection_plane)) |
                                             (dir_sign << intersection_plane));
            octant_stack[stack_pos] = updated_oct;

            px = ((updated_oct & 1u) ? half_size : 0.0f) + (sign_x ? half_size : 0.0f) + bx;
            py = ((updated_oct & 2u) ? half_size : 0.0f) + (sign_y ? half_size : 0.0f) + by;
            pz = ((updated_oct & 4u) ? half_size : 0.0f) + (sign_z ? half_size : 0.0f) + bz;

            continue;
        }

        // Update octant.
        octant_stack[stack_pos] = (uint8_t) ((oct_cur & ~(1u << intersection_plane)) |
                                             (dir_sign << intersection_plane));

        // Move the plane that the ray hit.
        const float step = dir_sign ? half_size : -half_size;
        if (intersection_plane == 0)
            px += step;
        else if (intersection_plane == 1)
            py += step;
        else
            pz += step;
    }

    // The ray didn't hit any voxel.
    return 0xFF000000;
}

void vx_render_frame(struct vx_octree *octree, struct vx_camera *camera, char *buffer) {
    pthread_t threads[RENDERING_THREADS];
    struct vx_render_context context;

    context.octree = octree;
    context.camera = camera;
    context.buffer = (uint32_t *) buffer;
    context.current_row = 0;

    // Start rendering threads.
    for (int t = 0; t < RENDERING_THREADS; ++t)
        pthread_create(&threads[t], NULL, vx_render_row, &context);

    // Wait for all threads to complete.
    for (int t = 0; t < RENDERING_THREADS; ++t)
        pthread_join(threads[t], NULL);
}

void *vx_render_row(void *render_context) {
    struct vx_render_context *rc = (struct vx_render_context *) render_context;

    float cosa = cosf(rc->camera->rotation);
    float sina = sinf(rc->camera->rotation);

    float *rv = rc->camera->rotation_vector;

    // x and y factors for ray vector to get correct field of view.
    float x_factor = rc->camera->tan_fov / (rc->camera->resolution[0] / 2);
    float y_factor = (rc->camera->tan_fov / (rc->camera->resolution[1] / 2)) *
                     ((float) rc->camera->resolution[1] / rc->camera->resolution[0]);

    const int res_x = rc->camera->resolution[0];
    const int res_y = rc->camera->resolution[1];
    const int half_res_x = res_x / 2;
    const int half_res_y = res_y / 2;

    const float ox = rc->camera->position[0];
    const float oy = rc->camera->position[1];
    const float oz = rc->camera->position[2];

    for (int32_t y = (rc->current_row)++; y < res_y; y = (rc->current_row)++) {
        const float ry = ((float) (y - half_res_y)) * y_factor;
        const float rz = 1.0f;
        uint32_t *row_buf = rc->buffer + y * res_x;

        for (int x = 0; x < res_x; ++x) {
            const float rx = ((float) (x - half_res_x)) * x_factor;
            const float dot = rv[0] * rx + rv[1] * ry + rv[2] * rz;
            const float dx = rv[0] * dot * (1 - cosa) + rx * cosa + (-rv[2] * ry + rv[1] * rz) * sina;
            const float dy = rv[1] * dot * (1 - cosa) + ry * cosa + (rv[2] * rx + rv[0] * rz) * sina;
            const float dz = rv[2] * dot * (1 - cosa) + rz * cosa + (-rv[1] * rx + rv[0] * ry) * sina;

            row_buf[x] = vx_ray_cast(rc->octree, ox, oy, oz, dx, dy, dz);
        }
    }

    return NULL;
}

uint32_t vx_append_to_octree(struct vx_octree *octree, void *data, int size) {
    // Check if we need to allocate more memory to fit the new data.
    if ((octree->size + size) > octree->allocated_size) {
        // Allocate at least double the memory. (Is this really desirable when the octree grows very large?)
        uint32_t new_allocated_size = octree->size + size;
        if (2 * octree->allocated_size > new_allocated_size)
            new_allocated_size = 2 * octree->allocated_size;
        octree->root = (vx_node *) realloc(octree->root, new_allocated_size * sizeof(struct vx_node));
        octree->allocated_size = new_allocated_size;
    }

    uint32_t pointer = octree->size;

    memcpy(&octree->root[octree->size], data, sizeof(struct vx_node) * size);
    octree->size += size;

    return pointer;
}

void vx_get_parent(
        struct vx_octree *octree, struct vx_node **parent, int *index, float x, float y, float z, int detail) {
    if (detail <= 0)
        return;

    uint32_t node = 0;

    if (detail <= 21) {
        uint64_t morton = vx_morton_path_64(x, y, z, detail);

        for (int i = detail - 1; i > 0; --i) {
            int octant = (int) ((morton >> (3 * i)) & 7u);
            uint8_t bit = (uint8_t) (1u << octant);
            if (octree->root[node].valid_masks & bit) {
                node = octree->root[node].child_pointers[octant];
            } else {
                struct vx_node new_node;
                new_node.leaf_mask = 0;
                new_node.valid_masks = 0;

                uint32_t pointer = vx_append_to_octree(octree, &new_node, 1);
                octree->root[node].child_pointers[octant] = pointer;
                octree->root[node].valid_masks |= bit;
                node = pointer;
            }
        }

        *parent = &octree->root[node];
        *index = (int) (morton & 7u);
        return;
    }

    float mid_point[3] = {0.5f, 0.5f, 0.5f};
    float node_size = 0.5f;

    for (int i = detail - 1; i >= 0; --i) {
        int bx = x > mid_point[0] ? 1 : 0;
        int by = y > mid_point[1] ? 1 : 0;
        int bz = z > mid_point[2] ? 1 : 0;
        int octant = bx | (by << 1) | (bz << 2);

        node_size *= 0.5f;

        mid_point[0] += bx ? node_size : -node_size;
        mid_point[1] += by ? node_size : -node_size;
        mid_point[2] += bz ? node_size : -node_size;

        if (i == 0) {
            // We found the parent of the node or voxel we wanted.
            *parent = &octree->root[node];
            *index = octant;
        } else {
            // This level contains a node.
            if (octree->root[node].valid_masks & (1 << octant)) {
                node = octree->root[node].child_pointers[octant];
            } else {
                struct vx_node new_node;
                new_node.leaf_mask = 0;
                new_node.valid_masks = 0;

                int pointer = vx_append_to_octree(octree, &new_node, 1);
                octree->root[node].child_pointers[octant] = pointer;
                octree->root[node].valid_masks |= (1 << octant);
                node = pointer;
            }
        }
    }
}

// TODO: Fix this temporary solution (eg. by switching to relative pointers).
void add_pointer(struct vx_octree *octree, uint32_t node, int amount) {
    for (int i = 0; i < 8; ++i) {
        if (octree->root[node].valid_masks & (1 << i)) {
            octree->root[node].child_pointers[i] += amount;
            if ((octree->root[node].leaf_mask & (1 << i)) == 0)
                add_pointer(octree, octree->root[node].child_pointers[i] - amount, amount);
        }
    }
}

int vx_load_model(struct vx_octree *octree, struct vx_octree *model) {
    if (octree->model_count == MODEL_LIMIT)
        return -1;

    int model_index = octree->model_count;

    // TODO: Fix better solution... This destroys the model octree.
    add_pointer(model, 0, octree->size);

    octree->models[octree->model_count++] = vx_append_to_octree(octree, model->root, model->size);

    return model_index;
}

vx_error vx_place_model(struct vx_octree *octree, int model, float x, float y, float z, int detail) {
    struct vx_node *parent;
    int index;

    if (model < 0 || model >= octree->model_count)
        return VX_ERROR_INVALID_MODEL;

    vx_get_parent(octree, &parent, &index, x, y, z, detail);

    parent->child_pointers[index] = octree->models[model];
    parent->valid_masks |= (1 << index);

    return VX_ERROR_OK;
}

HWY_AFTER_NAMESPACE();