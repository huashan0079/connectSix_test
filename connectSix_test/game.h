#pragma once
#pragma once
#include <iostream>
#include <string>
#include <cstdlib>
#include <ctime>
#include <vector>    // 用于 vector
#include <algorithm> // 用于 sort
#include <cstring>
#include <cmath>
#include <fstream>
#include <random>
#include <chrono>
//#include "jsoncpp/json.h"
#define GRIDSIZE 15
#define judge_black 0
#define judge_white 1
#define grid_blank 0
#define grid_black 1
#define grid_white -1

using namespace std;

int currBotColor; // 我所执子颜色（1为黑，-1为白，棋盘状态亦同）
int gridInfo[GRIDSIZE][GRIDSIZE] = { 0 }; // 先x后y，记录棋盘状态
int dx[] = { -1,-1,-1,0,0,1,1,1 };
int dy[] = { -1,0,1,-1,1,-1,0,1 };
std::vector<std::pair<int, int>> record_moves;
// 判断是否在地图内
inline bool inMap(int x, int y)
{
    if (x < 0 || x >= GRIDSIZE || y < 0 || y >= GRIDSIZE)
        return false;
    return true;
}


// 在坐标处落子，检查是否合法或模拟落子
bool ProcStep(int x0, int y0, int x1, int y1, int grid_color, bool check_only)
{
    if (x1 == -1 || y1 == -1) {
        if (!inMap(x0, y0) || gridInfo[x0][y0] != grid_blank)
            return false;
        if (!check_only) {
            gridInfo[x0][y0] = grid_color;
        }
        return true;
    }
    else {
        if ((!inMap(x0, y0)) || (!inMap(x1, y1)))
            return false;
        if (gridInfo[x0][y0] != grid_blank || gridInfo[x1][y1] != grid_blank)
            return false;
        if (!check_only) {
            gridInfo[x0][y0] = grid_color;
            gridInfo[x1][y1] = grid_color;
        }
        return true;
    }
}

bool checkDirection(int x, int y, int color, int dx, int dy) {
    int count = 1;
    // 正方向延伸
    for (int step = 1; step <= 5; step++) {
        int nx = x + dx * step;
        int ny = y + dy * step;
        if (nx < 0 || nx >= GRIDSIZE || ny < 0 || ny >= GRIDSIZE) break;
        if (gridInfo[nx][ny] == color) count++;
        else break;
    }
    // 反方向延伸
    for (int step = 1; step <= 5; step++) {
        int nx = x - dx * step;
        int ny = y - dy * step;
        if (nx < 0 || nx >= GRIDSIZE || ny < 0 || ny >= GRIDSIZE) break;
        if (gridInfo[nx][ny] == color) count++;
        else break;
    }
    return count >= 6;
}

int getWinner() {
    int dirs[4][2] = { {1,0}, {0,1}, {1,1}, {1,-1} };

    for (int i = 0; i < GRIDSIZE; i++) {
        for (int j = 0; j < GRIDSIZE; j++) {
            if (gridInfo[i][j] == 0) continue;
            int color = gridInfo[i][j];
            for (int d = 0; d < 4; d++) {
                if (checkDirection(i, j, color, dirs[d][0], dirs[d][1])) {
                    return color;
                }
            }
        }
    }
    return 0;
}



bool isDraw() {
    for (int i = 0; i < GRIDSIZE; i++) {
        for (int j = 0; j < GRIDSIZE; j++) {
            if (gridInfo[i][j] == 0) return false;
        }
    }
    return true;
}

// 重置棋盘
void initBoard() {
    memset(gridInfo, 0, sizeof(int) * GRIDSIZE * GRIDSIZE);
}

// 棋盘转字符串（用于保存）
string boardToString() {
    string s;
    for (int i = 0; i < GRIDSIZE; i++)
        for (int j = 0; j < GRIDSIZE; j++)
            s += to_string(gridInfo[i][j]) + " ";
    return s;
}

vector<pair<int, int>> getAllEmptyPositions() {
    vector<pair<int, int>> blanks;
    for (int i = 0; i < GRIDSIZE; i++) {
        for (int j = 0; j < GRIDSIZE; j++) {
            if (gridInfo[i][j] == 0) {
                blanks.push_back({ i, j });
            }
        }
    }
    return blanks;
}
