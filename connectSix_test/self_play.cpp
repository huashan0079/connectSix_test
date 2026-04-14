// simple_connect6_mcts.cpp
// 编译: g++ -std=c++11 -O2 simple_connect6_mcts.cpp -o mcts
// 运行: ./mcts

#include <iostream>
#include <vector>
#include <map>
#include <cmath>
#include <random>
#include <algorithm>
#include <cassert>
#include <fstream>
#include<string>
#include<sstream>
#include <numeric>
//#include "weights.h"
#include "Eigen/Dense"
#include "Eigen/Core"
#include "unsupported/Eigen/CXX11/Tensor"
const int BOARD_SIZE = 19;      // 先用 9x9 测试，速度更快
const int N_IN_ROW = 6;        // 六子棋
const int MAX_CAND = 200;  // 每次模拟的最大次数
// ------------------------------------------------------------
// 1. 游戏逻辑
// ------------------------------------------------------------

using namespace Eigen;
using Tensor3D = Tensor<float, 3>; // 通道, 高, 宽

const int NUM_FILTERS = 32;
const int NUM_RES_BLOCKS = 3;
const int POLICY_CHANNELS = 32;
const int VALUE_HIDDEN = 64;

// ==================== 权重结构体 ====================
struct ResBlockWeights {
    Tensor<float, 4> conv1_w; // [128,128,3,3]
    VectorXf bn1_g, bn1_b, bn1_m, bn1_v;
    Tensor<float, 4> conv2_w;
    VectorXf bn2_g, bn2_b, bn2_m, bn2_v;
};

struct AllWeights {
    Tensor<float, 4> conv_input_w; // [128,1,3,3]
    VectorXf conv_input_bn_g, conv_input_bn_b, conv_input_bn_m, conv_input_bn_v;

    std::vector<ResBlockWeights> res_blocks;

    Tensor<float, 4> policy_conv_w; // [32,128,1,1]
    VectorXf policy_bn_g, policy_bn_b, policy_bn_m, policy_bn_v;
    MatrixXf policy_fc_w; // [361, 32*19*19]
    VectorXf policy_fc_b;

    Tensor<float, 4> value_conv_w; // [1,128,1,1]
    VectorXf value_bn_g, value_bn_b, value_bn_m, value_bn_v;
    MatrixXf value_fc1_w; // [64, 361]
    VectorXf value_fc1_b;
    MatrixXf value_fc2_w; // [1, 64]
    float value_fc2_b;
};

// ==================== 神经网络推理类 ====================
class Connect6Net {
public:
    bool load_weights_from_txt(const std::string& filepath) {
        std::ifstream file(filepath);
        if (!file.is_open()) {
            std::cerr << "错误: 无法打开权重文件 " << filepath << std::endl;
            return false;
        }

        std::vector<float> all_weights;
        std::string line;
        while (std::getline(file, line)) {
            if (line.empty() || line.find('[') != std::string::npos) continue;
            std::stringstream ss(line);
            float val;
            while (ss >> val) all_weights.push_back(val);
        }
        file.close();

        std::cout << "成功加载 " << all_weights.size() << " 个参数" << std::endl;
        assign_weights(all_weights);
        return true;
    }

    bool load_weights_binary(const std::string& filepath) {
        std::ifstream file(filepath, std::ios::binary);
        if (!file) return false;

        file.seekg(0, std::ios::end);
        size_t file_size = file.tellg();
        file.seekg(0, std::ios::beg);

        size_t num_floats = file_size / sizeof(float);
        std::vector<float> weights(num_floats);
        file.read(reinterpret_cast<char*>(weights.data()), file_size);

        std::cout << "C++ 读取到 " << num_floats << " 个参数" << std::endl;

        assign_weights(weights);  // 这里面会打印实际使用的 idx
        return true;
    }

    Tensor3D pad_tensor(const Tensor3D& x, int pad) {
        int C = x.dimension(0);
        int H = x.dimension(1);
        int W = x.dimension(2);
        int newH = H + 2 * pad;
        int newW = W + 2 * pad;
        Tensor3D padded(C, newH, newW);
        padded.setZero();
        for (int c = 0; c < C; ++c)
            for (int i = 0; i < H; ++i)
                for (int j = 0; j < W; ++j)
                    padded(c, i + pad, j + pad) = x(c, i, j);
        return padded;
    }

    // im2col: 将输入特征图 (C, H, W) 转换为矩阵 (C*kh*kw, out_h*out_w)
    Eigen::MatrixXf im2col(const Tensor3D& x, int kh, int kw, int pad) {
        Tensor3D padded = pad_tensor(x, pad);
        int C = padded.dimension(0);
        int H = padded.dimension(1);
        int W = padded.dimension(2);
        int out_h = H - kh + 1;
        int out_w = W - kw + 1;
        int rows = C * kh * kw;
        int cols = out_h * out_w;
        Eigen::MatrixXf mat(rows, cols);

        int col_idx = 0;
        for (int i = 0; i < out_h; ++i) {
            for (int j = 0; j < out_w; ++j) {
                int row_idx = 0;
                for (int c = 0; c < C; ++c) {
                    for (int ki = 0; ki < kh; ++ki) {
                        for (int kj = 0; kj < kw; ++kj) {
                            mat(row_idx++, col_idx) = padded(c, i + ki, j + kj);
                        }
                    }
                }
                ++col_idx;
            }
        }
        return mat;
    }

    std::pair<std::vector<float>, float> predict(const std::vector<int>& board) {
        // 1. 输入: 361 -> [1,19,19]
        Tensor3D input(1, 19, 19);
        for (int i = 0; i < 19; ++i)
            for (int j = 0; j < 19; ++j)
                input(0, i, j) = static_cast<float>(board[i * 19 + j]);

        // 2. 输入卷积层
        auto x = conv_bn_relu(input, w.conv_input_w,
            w.conv_input_bn_g, w.conv_input_bn_b, w.conv_input_bn_m, w.conv_input_bn_v, 1);
        //print_tensor_stats("conv_input", x);

        // 3. 残差塔
        for (int i = 0; i < NUM_RES_BLOCKS; ++i) {
            x = res_block(x, w.res_blocks[i]);
            //print_tensor_stats("res_block_" + std::to_string(i), x);
        }

        // 4. Policy Head
        auto p = conv_bn_relu(x, w.policy_conv_w,
            w.policy_bn_g, w.policy_bn_b, w.policy_bn_m, w.policy_bn_v, 1);
        //print_tensor_stats("policy_conv", p);
        VectorXf policy = linear(flatten(p), w.policy_fc_w, w.policy_fc_b);
        //print_vector_stats("policy_fc", policy);

        // 5. Value Head
        auto v = conv_bn_relu(x, w.value_conv_w,
            w.value_bn_g, w.value_bn_b, w.value_bn_m, w.value_bn_v, 1);
        //print_tensor_stats("value_conv", v);
        VectorXf v_flat = flatten(v);
        VectorXf v_hidden = linear(v_flat, w.value_fc1_w, w.value_fc1_b);
        //print_vector_stats("value_fc1", v_hidden);
        v_hidden = v_hidden.cwiseMax(0.0f);
        //print_vector_stats("value_fc1_relu", v_hidden);
        float value = std::tanh(v_hidden.dot(w.value_fc2_w.row(0)) + w.value_fc2_b);

        //std::cout << "Final value: " << value << std::endl;

        std::vector<float> policy_vec(policy.data(), policy.data() + policy.size());
        return { policy_vec, value };
    }

private:
    AllWeights w;

    // ==================== 权重分配 ====================
    void assign_weights(const std::vector<float>& weights) {
        size_t idx = 0;
        
        // 输入卷积层
        idx = copy_to_vector(weights, idx, w.conv_input_bn_b, NUM_FILTERS);   // bias
        idx = copy_to_vector(weights, idx, w.conv_input_bn_m, NUM_FILTERS);   // running_mean
        idx = copy_to_vector(weights, idx, w.conv_input_bn_v, NUM_FILTERS);   // running_var
        idx = copy_to_vector(weights, idx, w.conv_input_bn_g, NUM_FILTERS);   // weight (gamma)
        // Conv 权重
        idx = copy_to_tensor(weights, idx, w.conv_input_w, { NUM_FILTERS, 1, 3, 3 });

        // 残差块
        w.res_blocks.resize(NUM_RES_BLOCKS);
        for (int i = 0; i < NUM_RES_BLOCKS; ++i) {
            auto& rb = w.res_blocks[i];
            idx = copy_to_vector(weights, idx, rb.bn1_b, NUM_FILTERS);
            idx = copy_to_vector(weights, idx, rb.bn1_m, NUM_FILTERS);
            idx = copy_to_vector(weights, idx, rb.bn1_v, NUM_FILTERS);
            idx = copy_to_vector(weights, idx, rb.bn1_g, NUM_FILTERS);
            // bn2
            idx = copy_to_vector(weights, idx, rb.bn2_b, NUM_FILTERS);
            idx = copy_to_vector(weights, idx, rb.bn2_m, NUM_FILTERS);
            idx = copy_to_vector(weights, idx, rb.bn2_v, NUM_FILTERS);
            idx = copy_to_vector(weights, idx, rb.bn2_g, NUM_FILTERS);
            // conv1
            idx = copy_to_tensor(weights, idx, rb.conv1_w, { NUM_FILTERS, NUM_FILTERS, 3, 3 });
            // conv2
            idx = copy_to_tensor(weights, idx, rb.conv2_w, { NUM_FILTERS, NUM_FILTERS, 3, 3 });
        }

        // Policy Head
        idx = copy_to_vector(weights, idx, w.policy_bn_b, POLICY_CHANNELS);
        idx = copy_to_vector(weights, idx, w.policy_bn_m, POLICY_CHANNELS);
        idx = copy_to_vector(weights, idx, w.policy_bn_v, POLICY_CHANNELS);
        idx = copy_to_vector(weights, idx, w.policy_bn_g, POLICY_CHANNELS);
        // Conv 权重后
        idx = copy_to_tensor(weights, idx, w.policy_conv_w, { POLICY_CHANNELS, NUM_FILTERS, 1, 1 });
        // FC 参数（按字母顺序：bias -> weight）
        idx = copy_to_vector(weights, idx, w.policy_fc_b, 361);
        idx = copy_to_matrix(weights, idx, w.policy_fc_w, 361, POLICY_CHANNELS * 19 * 19);

        // Value Head
        idx = copy_to_vector(weights, idx, w.value_bn_b, 1);
        idx = copy_to_vector(weights, idx, w.value_bn_m, 1);
        idx = copy_to_vector(weights, idx, w.value_bn_v, 1);
        idx = copy_to_vector(weights, idx, w.value_bn_g, 1);
        // Conv 权重后
        idx = copy_to_tensor(weights, idx, w.value_conv_w, { 1, NUM_FILTERS, 1, 1 });
        // FC 参数
        idx = copy_to_vector(weights, idx, w.value_fc1_b, VALUE_HIDDEN);
        idx = copy_to_matrix(weights, idx, w.value_fc1_w, VALUE_HIDDEN, 361);
        //idx = copy_to_vector(weights, idx, &w.value_fc2_b, 1);  // bias 是单个 float
        idx = copy_to_matrix(weights, idx, w.value_fc2_w, 1, VALUE_HIDDEN);
        if (idx < weights.size()) w.value_fc2_b = weights[idx++];

        std::cout << "权重分配完成" << std::endl;
        std::cout << "value_conv_w 前 5 个权重: ";
        for (int i = 0; i < 5 && i < w.value_conv_w.size(); ++i) {
            std::cout << *(w.value_conv_w.data() + i) << " ";
        }
        std::cout << std::endl;

        // 检查 value_conv_w 的维度
        /*std::cout << "value_conv_w 维度: ["
            << w.value_conv_w.dimension(0) << ", "
            << w.value_conv_w.dimension(1) << ", "
            << w.value_conv_w.dimension(2) << ", "
            << w.value_conv_w.dimension(3) << "]"
            << std::endl;*/
    }

    void print_tensor_stats(const std::string& name, const Tensor3D& t) {
        float mean = 0.0f, min_val = 1e9, max_val = -1e9;
        int count = 0;
        for (int c = 0; c < t.dimension(0); ++c) {
            for (int i = 0; i < t.dimension(1); ++i) {
                for (int j = 0; j < t.dimension(2); ++j) {
                    float val = t(c, i, j);
                    mean += val;
                    if (val < min_val) min_val = val;
                    if (val > max_val) max_val = val;
                    ++count;
                }
            }
        }
        mean /= count;
        std::cout << name << ": mean=" << mean << ", min=" << min_val << ", max=" << max_val << std::endl;
    }

    // 打印向量的统计信息
    void print_vector_stats(const std::string& name, const VectorXf& v) {
        float mean = v.mean();
        float min_val = v.minCoeff();
        float max_val = v.maxCoeff();
        std::cout << name << ": mean=" << mean << ", min=" << min_val << ", max=" << max_val << std::endl;
    }
    // 辅助复制函数
    size_t copy_to_vector(const std::vector<float>& src, size_t idx, VectorXf& dst, int n) {
        dst.resize(n);
        for (int i = 0; i < n; ++i) dst(i) = src[idx++];
        return idx;
    }

    size_t copy_to_matrix(const std::vector<float>& src, size_t idx, MatrixXf& dst, int rows, int cols) {
        dst.resize(rows, cols);
        // 关键修改：按 Eigen 的列优先顺序填充
        // 先遍历列，再遍历行
        for (int j = 0; j < cols; ++j) {
            for (int i = 0; i < rows; ++i) {
                dst(i, j) = src[idx++];
            }
        }
        return idx;
    }

    size_t copy_to_tensor(const std::vector<float>& src, size_t idx, Tensor<float, 4>& dst, std::array<int, 4> dims) {
        dst.resize(dims);
        for (int i = 0; i < dst.size(); ++i)
            *(dst.data() + i) = src[idx++];
        return idx;
    }

    // ==================== 层实现 ====================
    /*Tensor3D conv_bn_relu(const Tensor3D& x, const Tensor<float, 4>& W,
        const VectorXf& gamma, const VectorXf& beta,
        const VectorXf& mean, const VectorXf& var, int groups = 1) {

        int out_ch = W.dimension(0), in_ch = W.dimension(1);
        int kh = W.dimension(2), kw = W.dimension(3);
        int pad = (kh - 1) / 2;

        Tensor3D out(out_ch, 19, 19);
        out.setZero();
        
        // 针对 1x1 卷积的特殊处理（更可靠）
        if (kh == 1 && kw == 1) {
            for (int oc = 0; oc < out_ch; ++oc) {
                for (int ic = 0; ic < in_ch; ++ic) {
                    // 对于 1x1 卷积，权重就是 W(oc, ic, 0, 0)
                    float w = W(oc, ic, 0, 0);
                    if (w == 0.0f) continue;  // 跳过零权重，加速
                    for (int i = 0; i < 19; ++i) {
                        for (int j = 0; j < 19; ++j) {
                            out(oc, i, j) += x(ic, i, j) * w;
                        }
                    }
                }
                if (out_ch == 1) {  // value_conv
                    std::cout << "value_conv BN 参数: gamma=" << gamma(0)
                        << ", beta=" << beta(0) << ", mean=" << mean(0)
                        << ", var=" << var(0) << std::endl;

                    // 打印卷积后、BN 前的值（中心点）
                    std::cout << "value_conv 卷积后 (BN前) 中心点: " << out(0, 9, 9) << std::endl;
                }
                // BN + ReLU
    float inv_std = 1.0f / std::sqrt(var(oc) + 1e-5f);
    for (int i = 0; i < 19; ++i) {
        for (int j = 0; j < 19; ++j) {
            float val = out(oc, i, j);
            val = gamma(oc) * (val - mean(oc)) * inv_std + beta(oc);
            out(oc, i, j) = std::max(0.0f, val);
        }
    }
            }
            return out;
        }

        // 原有的 3x3 卷积逻辑（保持不变）
        for (int oc = 0; oc < out_ch; ++oc) {
            for (int ic = 0; ic < in_ch; ++ic) {
                for (int i = 0; i < 19; ++i) {
                    for (int j = 0; j < 19; ++j) {
                        float sum = 0.0f;
                        for (int ki = 0; ki < kh; ++ki) {
                            for (int kj = 0; kj < kw; ++kj) {
                                int ii = i + ki - pad, jj = j + kj - pad;
                                if (ii >= 0 && ii < 19 && jj >= 0 && jj < 19)
                                    sum += x(ic, ii, jj) * W(oc, ic, ki, kj);
                            }
                        }
                        out(oc, i, j) += sum;
                    }
                }
            }
            // BN + ReLU
            float inv_std = 1.0f / std::sqrt(var(oc) + 1e-5f);
            for (int i = 0; i < 19; ++i)
                for (int j = 0; j < 19; ++j)
                    out(oc, i, j) = std::max(0.0f, gamma(oc) * (out(oc, i, j) - mean(oc)) * inv_std + beta(oc));
        }
        return out;
    }*/

    Tensor3D conv_bn_relu(const Tensor3D& x, const Tensor<float, 4>& W,
        const VectorXf& gamma, const VectorXf& beta,
        const VectorXf& mean, const VectorXf& var, int groups = 1) {
        int out_ch = W.dimension(0);
        int in_ch = W.dimension(1);
        int kh = W.dimension(2);
        int kw = W.dimension(3);
        int pad = (kh - 1) / 2;  // 3x3 -> pad=1, 1x1 -> pad=0
        int H = x.dimension(1);
        int W_ = x.dimension(2);
        int out_h = H;  // 因为 pad 后卷积输出尺寸不变 (same padding)
        int out_w = W_;

        // 1x1 卷积直接使用优化循环（无需 im2col）
        if (kh == 1 && kw == 1) {
            Tensor3D out(out_ch, out_h, out_w);
            out.setZero();
            for (int oc = 0; oc < out_ch; ++oc) {
                for (int ic = 0; ic < in_ch; ++ic) {
                    float w = W(oc, ic, 0, 0);
                    if (w == 0.0f) continue;
                    for (int i = 0; i < out_h; ++i)
                        for (int j = 0; j < out_w; ++j)
                            out(oc, i, j) += x(ic, i, j) * w;
                }
                // BN + ReLU
                float inv_std = 1.0f / std::sqrt(var(oc) + 1e-5f);
                for (int i = 0; i < out_h; ++i)
                    for (int j = 0; j < out_w; ++j) {
                        float val = out(oc, i, j);
                        val = gamma(oc) * (val - mean(oc)) * inv_std + beta(oc);
                        out(oc, i, j) = std::max(0.0f, val);
                    }
            }
            return out;
        }

        // ========== 3x3 卷积：im2col + 矩阵乘法 ==========
        // 1. im2col 将输入转为矩阵 (in_ch*kh*kw, out_h*out_w)
        Eigen::MatrixXf im2col_mat = im2col(x, kh, kw, pad);  // rows = in_ch*kh*kw, cols = out_h*out_w

        // 2. 将卷积核转为矩阵 (out_ch, in_ch*kh*kw)
        Eigen::MatrixXf kernel_mat(out_ch, in_ch * kh * kw);
        int idx = 0;
        for (int oc = 0; oc < out_ch; ++oc) {
            int col = 0;
            for (int ic = 0; ic < in_ch; ++ic) {
                for (int ki = 0; ki < kh; ++ki) {
                    for (int kj = 0; kj < kw; ++kj) {
                        kernel_mat(oc, col++) = W(oc, ic, ki, kj);
                    }
                }
            }
        }
                        

        // 3. 矩阵乘法： (out_ch, out_h*out_w)
        Eigen::MatrixXf conv_out = kernel_mat * im2col_mat;

        // 4. 转换为 Tensor3D 并应用 BN + ReLU
        Tensor3D out(out_ch, out_h, out_w);
        for (int oc = 0; oc < out_ch; ++oc) {
            float inv_std = 1.0f / std::sqrt(var(oc) + 1e-5f);
            for (int i = 0; i < out_h; ++i) {
                for (int j = 0; j < out_w; ++j) {
                    float val = conv_out(oc, i * out_w + j);
                    val = gamma(oc) * (val - mean(oc)) * inv_std + beta(oc);
                    out(oc, i, j) = std::max(0.0f, val);
                }
            }
        }
        return out;
    }

    Tensor3D res_block(Tensor3D x, const ResBlockWeights& w) {
        Tensor3D residual = x;
        x = conv_bn_relu(x, w.conv1_w, w.bn1_g, w.bn1_b, w.bn1_m, w.bn1_v);
        x = conv_bn_relu(x, w.conv2_w, w.bn2_g, w.bn2_b, w.bn2_m, w.bn2_v);

        // 残差连接 + ReLU
        for (int c = 0; c < NUM_FILTERS; ++c)
            for (int i = 0; i < 19; ++i)
                for (int j = 0; j < 19; ++j)
                    x(c, i, j) = std::max(0.0f, x(c, i, j) + residual(c, i, j));
        return x;
    }

    VectorXf flatten(const Tensor3D& x) {
        VectorXf flat(x.size());
        int idx = 0;
        for (int c = 0; c < x.dimension(0); ++c)
            for (int i = 0; i < 19; ++i)
                for (int j = 0; j < 19; ++j)
                    flat(idx++) = x(c, i, j);
        return flat;
    }

    VectorXf linear(const VectorXf& x, const MatrixXf& W, const VectorXf& b) {
        return W * x + b;
    }
};


class Connect6Game {
public:
    Connect6Game() {
        board_.resize(BOARD_SIZE, std::vector<int>(BOARD_SIZE, 0));
        current_player_ = 1; // 黑先
        move_count_ = 0;
        done_ = false;
        winner_ = 0;
    }

    Connect6Game clone() const {
        Connect6Game g;
        g.board_ = board_;
        g.current_player_ = current_player_;
        g.move_count_ = move_count_;
        g.done_ = done_;
        g.winner_ = winner_;
        return g;
    }

    std::vector<int> get_canonical_board() const {
        std::vector<int> board(BOARD_SIZE * BOARD_SIZE, 0);
        for (int i = 0; i < BOARD_SIZE; ++i) {
            for (int j = 0; j < BOARD_SIZE; ++j) {
                int idx = i * BOARD_SIZE + j;
                if (board_[i][j] == current_player_) board[idx] = 1;
                else if (board_[i][j] != 0) board[idx] = -1;
            }
        }
        return board;
    }

    // 返回所有空位
    std::vector<std::pair<int, int>> get_valid_moves() const {
        auto all_moves = get_all_valid_moves();
        int center = BOARD_SIZE / 2;

        // 计算每个落子的“得分”（距中心越近得分越高）
        std::vector<std::pair<int, std::pair<int, int>>> scored;
        for (auto m : all_moves) {
            int dist = abs(m.first - center) + abs(m.second - center);
            int score = -dist;  // 距离越小，分数越高
            scored.push_back({ score, m });
        }

        // 按得分排序，取前 max_candidates 个
        std::sort(scored.begin(), scored.end(), std::greater<>());

        std::vector<std::pair<int, int>> result;
        for (int i = 0; i < std::min(MAX_CAND, (int)scored.size()); ++i) {
            result.push_back(scored[i].second);
        }
        return result;
    }
    std::vector<std::pair<int, int>> get_all_valid_moves() const {
        std::vector<std::pair<int, int>> moves;
        if (done_) return moves;
        for (int i = 0; i < BOARD_SIZE; ++i)
            for (int j = 0; j < BOARD_SIZE; ++j)
                if (board_[i][j] == 0)
                    moves.push_back({ i, j });
        return moves;
    }
    // 本回合需要下几子
    int stones_to_place() const {
        return (move_count_ == 0) ? 1 : 2;
    }

    // 落子 (传入一个或多个坐标)
    void make_move(const std::vector<std::pair<int, int>>& moves) {
        if (done_) return;
        for (auto [x, y] : moves) {
            board_[x][y] = current_player_;
        }
        move_count_ += moves.size();

        // 检查胜负
        int w = check_winner();
        if (w != 0) {
            done_ = true;
            winner_ = w;
        }
        else if (get_valid_moves().empty()) {
            done_ = true;
            winner_ = -1; // 平局
        }

        current_player_ = 3 - current_player_;
    }

    // 重载单步落子 (MCTS 内部用)
    void make_move(std::pair<int, int> m) {
        make_move(std::vector<std::pair<int, int>>{m});
    }

    bool is_done() const { return done_; }
    int get_winner() const { return winner_; }
    int get_current_player() const { return current_player_; }
    int get_move_count() const { return move_count_; }

    void print() const {
        for (int i = 0; i < BOARD_SIZE; ++i) {
            for (int j = 0; j < BOARD_SIZE; ++j) {
                char c = (board_[i][j] == 1) ? 'X' : (board_[i][j] == 2) ? 'O' : '.';
                std::cout << c << ' ';
            }
            std::cout << '\n';
        }
    }

private:
    std::vector<std::vector<int>> board_;
    int current_player_;
    int move_count_;
    bool done_;
    int winner_;

    int check_winner() const {
        // 四个方向: 水平, 垂直, 主对角线, 副对角线
        int dirs[4][2] = { {1,0}, {0,1}, {1,1}, {1,-1} };
        for (int i = 0; i < BOARD_SIZE; ++i) {
            for (int j = 0; j < BOARD_SIZE; ++j) {
                int p = board_[i][j];
                if (p == 0) continue;
                for (auto& d : dirs) {
                    int cnt = 1;
                    int nx = i + d[0], ny = j + d[1];
                    while (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE && board_[nx][ny] == p) {
                        ++cnt;
                        nx += d[0];
                        ny += d[1];
                    }
                    nx = i - d[0]; ny = j - d[1];
                    while (nx >= 0 && nx < BOARD_SIZE && ny >= 0 && ny < BOARD_SIZE && board_[nx][ny] == p) {
                        ++cnt;
                        nx -= d[0];
                        ny -= d[1];
                    }
                    if (cnt >= N_IN_ROW) return p;
                }
            }
        }
        return 0;
    }
};
struct ActionCompare {
    bool operator()(const std::vector<std::pair<int, int>>& a,
        const std::vector<std::pair<int, int>>& b) const {
        if (a.size() != b.size()) return a.size() < b.size();
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] != b[i]) return a[i] < b[i];
        }
        return false;
    }
};
// ------------------------------------------------------------
// 2. MCTS 节点
// ------------------------------------------------------------
struct MCTSNode {
    int visits = 0;
    double value = 0.0;
    std::map<std::vector<std::pair<int, int>>, MCTSNode*, ActionCompare> children;
    MCTSNode* parent = nullptr;
    std::vector<std::pair<int, int>> move;

    ~MCTSNode() { for (auto& c : children) delete c.second; }
};

// ------------------------------------------------------------
// 3. MCTS 搜索器
// ------------------------------------------------------------
class MCTS {
public:
    MCTS(int sim_limit = 200, Connect6Net* model = nullptr) : sim_limit_(sim_limit), model_(model)  {
        std::random_device rd;
        gen_ = std::mt19937(rd());
    }

    
    std::vector<std::pair<int, int>> search(const Connect6Game& root_game) {
        MCTSNode root;

        for (int i = 0; i < sim_limit_; ++i) {
            Connect6Game sim_game = root_game.clone();
            MCTSNode* node = &root;
            int max_children = std::min(MAX_CAND, (int)sim_game.get_valid_moves().size());

            // 1. Select,如果子节点包括所有情况，则根据公式进入一个子节点
            while (node->children.size() == max_children && !node->children.empty() && !sim_game.is_done()) {
                node = select_ucb(node);
                sim_game.make_move(node->move);
            }

            // 2. Expand
            if (!sim_game.is_done()) {
                auto untried = get_untried_actions(node, sim_game);//找可用子节点
                if (!untried.empty()) {
                    std::vector<float> probs;
                    if (model_ != nullptr) {
                        // 获取神经网络对当前局面的 policy
                        auto board = sim_game.get_canonical_board();
                        auto [policy, _] = model_->predict(board);

                        // 提取 untried 动作的概率
                        for (const auto& action : untried) {
                            // 对于单子动作，取对应位置的概率
                            // 对于两子动作，取两个位置的平均概率
                            float p = 0.0f;
                            for (const auto& m : action) {
                                p += policy[m.first * BOARD_SIZE + m.second];
                            }
                            p /= action.size();
                            probs.push_back(p);
                        }

                        // 归一化
                        float sum = std::accumulate(probs.begin(), probs.end(), 0.0f);
                        if (sum > 0) {
                            for (auto& p : probs) p /= sum;
                        }
                        else {
                            probs.assign(untried.size(), 1.0f / untried.size());
                        }
                    }
                    else {
                        // 无模型时，均匀分布
                        probs.assign(untried.size(), 1.0f / untried.size());
                    }

                    // 按概率采样
                    std::discrete_distribution<> dist(probs.begin(), probs.end());
                    auto move = untried[dist(gen_)];
                    sim_game.make_move(move);
                    node = add_child(node, move);
                }
            }

            // 3. Simulate (Rollout)
            double result;
            if (model_ != nullptr) {
                auto board = sim_game.get_canonical_board();
                auto [_, value] = model_->predict(board);
                result = value;  // value 已经在 [-1, 1] 范围内
            }
            else {
                // 无模型时，回退到纯随机 Rollout
                while (!sim_game.is_done()) {
                    int stones = sim_game.stones_to_place();
                    auto moves = sim_game.get_all_valid_moves();
                    std::vector<std::pair<int, int>> selected;
                    for (int j = 0; j < stones && !moves.empty(); ++j) {
                        std::uniform_int_distribution<> dis(0, moves.size() - 1);
                        int idx = dis(gen_);
                        selected.push_back(moves[idx]);
                        moves.erase(moves.begin() + idx);
                    }
                    sim_game.make_move(selected);
                }
                if (sim_game.get_winner() == -1) result = 0.0;
                else result = (sim_game.get_winner() == root_game.get_current_player()) ? 1.0 : -1.0;
            }

            // 4. Backpropagate
            

            while (node) {
                node->visits++;
                node->value += result;
                result = -result;
                node = node->parent;
            }
        }

        root_visits_.clear();
        root_total_visits_ = 0;
        for (auto& [move, child] : root.children) {
            root_visits_[move] = child->visits;
            root_total_visits_ += child->visits;
        }

        // 选访问次数最多的子节点
        std::vector<std::pair<int, int>> best_move;
        int max_visits = -1;
        for (auto& [move, child] : root.children) {
            if (child->visits > max_visits) {
                max_visits = child->visits;
                best_move = move;
            }
        }
        return best_move;
    }

    std::vector<float> get_visit_distribution() const {
        std::vector<float> distribution(361, 0.0f);  // 361 维，全 0

        if (root_total_visits_ == 0) return distribution;

        for (auto& [move, visits] : root_visits_) {
            float prob = (float)visits / root_total_visits_;

            // 关键：把动作的概率分配到 361 维向量上
            if (move.size() == 1) {
                // 第一回合：单子动作
                int idx = move[0].first * BOARD_SIZE + move[0].second;
                distribution[idx] = prob;
            }
            else {
                // 后续回合：两子动作，概率平分给两个位置
                float half_prob = prob / 2.0f;
                for (auto& m : move) {
                    int idx = m.first * BOARD_SIZE + m.second;
                    distribution[idx] += half_prob;
                }
            }
        }
        return distribution;
    }

private:
    int sim_limit_;
    std::mt19937 gen_;
    std::map<std::vector<std::pair<int, int>>, int> root_visits_;
    int root_total_visits_ = 0;
    Connect6Net* model_;
    std::vector<std::vector<std::pair<int, int>>> get_untried_actions(
        MCTSNode* node, const Connect6Game& game) {
        int stones = game.stones_to_place();
        std::vector<std::vector<std::pair<int, int>>> actions;
        auto moves = game.get_valid_moves();
        if (stones == 1) {
            // 第一回合：每个动作是长度为 1 的列表
            
            for (auto m : moves) {
                std::vector<std::pair<int, int>> action = { m };  // 长度为 1
                if (node->children.find(action) == node->children.end()) {
                    actions.push_back(action);
                }
            }
        }
        else {
            // 后续回合：每个动作是长度为 2 的列表
            
            for (size_t i = 0; i < moves.size(); ++i) {
                for (size_t j = i + 1; j < moves.size(); ++j) {
                    std::vector<std::pair<int, int>> action = { moves[i], moves[j] };  // 长度为 2
                    if (node->children.find(action) == node->children.end()) {
                        actions.push_back(action);
                    }
                }
            }
        }
        return actions;
    }

    MCTSNode* select_ucb(MCTSNode* node) {
        double best_score = -1e9;
        MCTSNode* best_child = nullptr;
        for (auto& [move, child] : node->children) {
            double exploit = child->value / (child->visits + 1e-9);
            double explore = 0.3 * std::sqrt(std::log(node->visits + 1) / (child->visits + 1e-9));
            double score = exploit + explore;
            if (score > best_score) {
                best_score = score;
                best_child = child;
            }
        }
        return best_child;
    }

   

    MCTSNode* add_child(MCTSNode* parent, std::vector<std::pair<int, int>> move) {
        MCTSNode* child = new MCTSNode();
        child->parent = parent;
        child->move = move;
        parent->children[move] = child;
        return child;
    }
};

// ------------------------------------------------------------
// 4. 测试：AI vs 随机
// ------------------------------------------------------------
void random_move(Connect6Game& game) {
    auto moves = game.get_valid_moves();
    int num = game.stones_to_place();
    std::random_device rd;
    std::mt19937 gen(rd());
    std::shuffle(moves.begin(), moves.end(), gen);
    std::vector<std::pair<int, int>> selected;
    for (int i = 0; i < num && i < (int)moves.size(); ++i)
        selected.push_back(moves[i]);
    game.make_move(selected);
}

struct HistoryItem {
    std::vector<int> state;   // 当前玩家视角的棋盘
    std::vector<float> policy;           // MCTS 访问概率分布
    int player; // 当前玩家
    
};

int main() {
    int wins = 0, games = 100;
    int equals = 0;
    Connect6Net model;

    // 加载权重文件（放在同目录下）
    if (!model.load_weights_binary("model_weights1.bin")) {
        std::cerr << "加载嵌入权重失败！" << std::endl;
        return 1;
    }
    
    std::vector<int> board(361, 0); // 空棋盘
    auto [policy, value] = model.predict(board);
    std::cout << "Value: " << value << std::endl; // 预期接近 0
    for (int i = 0; i < games; ++i) {
        Connect6Game game;
        MCTS mcts(100,&model);  // 1000 次模拟
        std::vector<HistoryItem> game_history;
        while (!game.is_done()) {
            if (game.get_current_player() == 1) {
                // 直接调用一次 search，返回完整动作
                auto start = std::chrono::steady_clock::now();
                auto action = mcts.search(game);
                auto end = std::chrono::steady_clock::now();
                auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
                std::cout << "MCTS search took " << duration_ms << " ms" << std::endl;
               
                HistoryItem item;
                item.state = game.get_canonical_board();  // 需要在 Connect6Game 中实现
                std::cout << "state size: " << item.state.size() << std::endl;  // 应该输出 361

                item.policy = mcts.get_visit_distribution();
                item.player = game.get_current_player();
                game_history.push_back(item);
                game.make_move(action);
                // 在真实棋盘上执行
                std::cout << "AI 下: ";
                for (auto m : action) std::cout << "(" << m.first << "," << m.second << ") ";
                std::cout << "\n";
            }
            else {
                //random_move(game);
               auto action = mcts.search(game);
                // 在真实棋盘上执行
                
                HistoryItem item;
                item.state = game.get_canonical_board();  // 需要在 Connect6Game 中实现
                std::cout << "state size: " << item.state.size() << std::endl;  // 应该输出 361

                item.policy = mcts.get_visit_distribution();
                item.player = game.get_current_player();
                game_history.push_back(item);
                game.make_move(action);
                std::cout << "随机下\n";
            }
            game.print();
            std::cout << "-----\n";
        }
        if (game.get_winner() == 1) wins++;
        else if( game.get_winner() == -1) equals++;

        int winner = game.get_winner();
        std::ofstream fout("training_data1.bin", std::ios::binary | std::ios::app);

        for (auto& item : game_history) {
            float value = (winner == item.player) ? 1.0f : -1.0f;

            // 写入 state (361 个 float)
            fout.write(reinterpret_cast<const char*>(item.state.data()), 361 * sizeof(int));
            // 写入 policy (361 个 float) 
            fout.write(reinterpret_cast<const char*>(item.policy.data()), 361 * sizeof(float));
            // 写入 value (1 个 float)
            fout.write(reinterpret_cast<const char*>(&value), sizeof(float));
        }
        fout.close();

        std::cout << "第" << i + 1 << "局结束，胜者: " << game.get_winner() << "\n\n";
        
    }
    std::cout << "胜率: " << wins << "/" << games << " = " << (double)wins / games * 100 << "%\n";
    std::cout << "平局率: " << equals << "/" << games << " = " << (double)equals / games * 100 << "%\n";
    return 0;
}