#include <iostream>
#include <iomanip>
#include <cmath>
#include <ctime>
#include <cstdlib>
using namespace std;

// ========== 内存管理工具函数 ==========
double** allocMatrix(int n) {
    double** mat = new double*[n];
    for (int i = 0; i < n; ++i) {
        mat[i] = new double[n]();
    }
    return mat;
}

void freeMatrix(double** mat, int n) {
    for (int i = 0; i < n; ++i) delete[] mat[i];
    delete[] mat;
}

// 复制矩阵
double** copyMatrix(double** src, int n) {
    double** dest = allocMatrix(n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            dest[i][j] = src[i][j];
    return dest;
}

// 用 [-1,1] 的随机数填充矩阵 / 向量
void randFillMatrix(double** mat, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            mat[i][j] = 2.0 * rand() / RAND_MAX - 1.0;
}

void randFillVector(double* vec, int n) {
    for (int i = 0; i < n; ++i)
        vec[i] = 2.0 * rand() / RAND_MAX - 1.0;
}

// 输出矩阵和向量（辅助观察）
void printMatrix(double** mat, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j)
            cout << setw(10) << mat[i][j] << " ";
        cout << "\n";
    }
}

void printVector(double* vec, int n, const char* name = "x") {
    cout << name << " = [";
    for (int i = 0; i < n; ++i) {
        cout << vec[i];
        if (i < n - 1) cout << ", ";
    }
    cout << "]\n";
}

// ==================== 任务1：行列式计算 ====================

// 1. 递归展开法 (仅适合小矩阵，n≤10)
double recursiveDeterminant(double** a, int n) {
    if (n == 1) return a[0][0];
    double det = 0.0;
    double** sub = allocMatrix(n - 1);   // 代数余子式矩阵
    for (int col = 0; col < n; ++col) {
        // 构造去掉第0行第col列的子矩阵
        for (int i = 1; i < n; ++i) {
            int subCol = 0;
            for (int j = 0; j < n; ++j) {
                if (j == col) continue;
                sub[i - 1][subCol++] = a[i][j];
            }
        }
        double sign = (col % 2 == 0) ? 1.0 : -1.0;
        det += sign * a[0][col] * recursiveDeterminant(sub, n - 1);
    }
    freeMatrix(sub, n - 1);
    return det;
}

// 2. 列主元高斯消元法求行列式
double gaussDeterminant(double** a, int n) {
    double** mat = copyMatrix(a, n);
    double det = 1.0;
    for (int i = 0; i < n; ++i) {
        // 选列主元
        int pivot = i;
        for (int j = i + 1; j < n; ++j)
            if (fabs(mat[j][i]) > fabs(mat[pivot][i])) pivot = j;
        if (fabs(mat[pivot][i]) < 1e-12) { // 奇异矩阵
            freeMatrix(mat, n);
            return 0.0;
        }
        // 交换行
        if (pivot != i) {
            for (int j = 0; j < n; ++j) swap(mat[i][j], mat[pivot][j]);
            det *= -1.0;   // 交换行改变行列式符号
        }
        det *= mat[i][i];
        // 消去下方行
        for (int j = i + 1; j < n; ++j) {
            double factor = mat[j][i] / mat[i][i];
            for (int k = i + 1; k < n; ++k)
                mat[j][k] -= factor * mat[i][k];
        }
    }
    freeMatrix(mat, n);
    return det;
}

// 3. 列主元 LU 分解法求行列式
double luDeterminant(double** a, int n) {
    double** mat = copyMatrix(a, n);
    int* pivot = new int[n];      // 记录行交换
    int pivotCount = 0;
    for (int i = 0; i < n; ++i) pivot[i] = i;

    for (int i = 0; i < n; ++i) {
        // 选主元
        int p = i;
        for (int j = i + 1; j < n; ++j)
            if (fabs(mat[j][i]) > fabs(mat[p][i])) p = j;
        if (fabs(mat[p][i]) < 1e-12) {
            delete[] pivot;
            freeMatrix(mat, n);
            return 0.0;
        }
        if (p != i) {
            swap(pivot[i], pivot[p]);
            for (int j = 0; j < n; ++j) swap(mat[i][j], mat[p][j]);
            ++pivotCount;
        }
        // 计算乘子并更新子矩阵
        for (int j = i + 1; j < n; ++j) {
            mat[j][i] /= mat[i][i];
            for (int k = i + 1; k < n; ++k)
                mat[j][k] -= mat[j][i] * mat[i][k];
        }
    }
    // 行列式为 U 对角线乘积，符号由行交换次数决定
    double det = (pivotCount % 2 == 0) ? 1.0 : -1.0;
    for (int i = 0; i < n; ++i) det *= mat[i][i];
    delete[] pivot;
    freeMatrix(mat, n);
    return det;
}

// ==================== 任务2：方程组求解 ====================

// 4. 直接法：列主元高斯消元求解 Ax = b
void directSolve(double** a, double* b, double* x, int n) {
    double** aug = allocMatrix(n);
    double* bb = new double[n];
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) aug[i][j] = a[i][j];
        bb[i] = b[i];
    }

    // 消元过程
    for (int i = 0; i < n; ++i) {
        int p = i;
        for (int j = i + 1; j < n; ++j)
            if (fabs(aug[j][i]) > fabs(aug[p][i])) p = j;
        if (p != i) {
            for (int j = 0; j < n; ++j) swap(aug[i][j], aug[p][j]);
            swap(bb[i], bb[p]);
        }
        for (int j = i + 1; j < n; ++j) {
            double factor = aug[j][i] / aug[i][i];
            for (int k = i; k < n; ++k)
                aug[j][k] -= factor * aug[i][k];
            bb[j] -= factor * bb[i];
        }
    }
    // 回代求解
    for (int i = n - 1; i >= 0; --i) {
        double sum = bb[i];
        for (int j = i + 1; j < n; ++j)
            sum -= aug[i][j] * x[j];
        x[i] = sum / aug[i][i];
    }
    delete[] bb;
    freeMatrix(aug, n);
}

// 5. 迭代法：高斯-赛德尔迭代
//    返回值：true 表示收敛，false 表示达到最大迭代次数仍未收敛
bool gaussSeidel(double** a, double* b, double* x, int n,
                 double tol, int maxIter, int& iterUsed) {
    double* xOld = new double[n];
    for (int i = 0; i < n; ++i) x[i] = 0.0;   // 初始解设为 0

    for (int iter = 1; iter <= maxIter; ++iter) {
        for (int i = 0; i < n; ++i) xOld[i] = x[i];
        // 一次迭代
        for (int i = 0; i < n; ++i) {
            double sum = b[i];
            for (int j = 0; j < n; ++j) {
                if (j != i) sum -= a[i][j] * x[j];
            }
            x[i] = sum / a[i][i];
        }
        // 检查相邻两次迭代的无穷范数差
        double maxDiff = 0.0;
        for (int i = 0; i < n; ++i) {
            double diff = fabs(x[i] - xOld[i]);
            if (diff > maxDiff) maxDiff = diff;
        }
        if (maxDiff < tol) {
            iterUsed = iter;
            delete[] xOld;
            return true;
        }
    }
    iterUsed = maxIter;
    delete[] xOld;
    return false;
}

// ---------- 主函数 ----------
int main() {
    srand(static_cast<unsigned>(time(0)));
    cout << fixed << setprecision(6);

    // ==============================
    // 任务1：行列式计算测试
    // ==============================
    cout << "================== 任务1：行列式计算 ==================\n\n";

    // 构建题目给定的 3x3 矩阵
    const int n1 = 3;
    double givenA[3][3] = {
        {2, -1, -1},
        {1,  5, -1},
        {1,  1, 10}
    };
    double** A1 = allocMatrix(n1);
    for (int i = 0; i < n1; ++i)
        for (int j = 0; j < n1; ++j)
            A1[i][j] = givenA[i][j];

    cout << "给定矩阵 A (3x3):\n";
    printMatrix(A1, n1);

    // 递归法 (仅用于小矩阵)
    clock_t start, end;
    start = clock();
    double detRec = recursiveDeterminant(A1, n1);
    end = clock();
    cout << "\n递归法      det = " << detRec
         << "  时间 = " << double(end - start)/CLOCKS_PER_SEC << " s\n";

    start = clock();
    double detGauss = gaussDeterminant(A1, n1);
    end = clock();
    cout << "消元法      det = " << detGauss
         << "  时间 = " << double(end - start)/CLOCKS_PER_SEC << " s\n";

    start = clock();
    double detLU = luDeterminant(A1, n1);
    end = clock();
    cout << "LU分解法    det = " << detLU
         << "  时间 = " << double(end - start)/CLOCKS_PER_SEC << " s\n";

    freeMatrix(A1, n1);

    // 不同维数随机矩阵的运行时间比较
    cout << "\n不同维度下三种方法的运行时间（随机矩阵 [-1,1]）：\n";
    cout << setw(6)  << "维数"
         << setw(18) << "递归法(s)"
         << setw(18) << "消元法(s)"
         << setw(18) << "LU分解(s)" << "\n";

    int dims[] = {4, 6, 8, 10, 15, 20, 30, 40, 50};
    int numDims = sizeof(dims)/sizeof(dims[0]);
    for (int i = 0; i < numDims; ++i) {
        int d = dims[i];
        double** M = allocMatrix(d);
        randFillMatrix(M, d);

        double tRec = -1.0;
        if (d <= 10) {
            start = clock();
            volatile double tmp = recursiveDeterminant(M, d); // 防止被优化掉
            end = clock();
            tRec = double(end - start) / CLOCKS_PER_SEC;
        }

        start = clock();
        volatile double tmpG = gaussDeterminant(M, d);
        end = clock();
        double tGauss = double(end - start) / CLOCKS_PER_SEC;

        start = clock();
        volatile double tmpL = luDeterminant(M, d);
        end = clock();
        double tLU = double(end - start) / CLOCKS_PER_SEC;

        cout << setw(6) << d;
        if (d <= 10) cout << setw(18) << tRec;
        else         cout << setw(18) << "---";
        cout << setw(18) << tGauss << setw(18) << tLU << "\n";
        freeMatrix(M, d);
    }
    cout << "（递归法仅测试维数 ≤10，避免运行时间过长）\n";

    // ==============================
    // 任务2：方程组求解测试
    // ==============================
    cout << "\n================== 任务2：方程组求解 ==================\n\n";

    // 给定方程组 A x = b
    double** A_eq = allocMatrix(3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            A_eq[i][j] = givenA[i][j];
    double b_eq[3] = {-5, 8, 11};

    cout << "给定方程组：A x = b\n";
    cout << "A = \n";
    printMatrix(A_eq, 3);
    cout << "b = ";
    printVector(b_eq, 3, "b");

    // 直接法求解
    double x_dir[3];
    start = clock();
    directSolve(A_eq, b_eq, x_dir, 3);
    end = clock();
    cout << "\n直接法（列主元消元）求解结果：\n";
    printVector(x_dir, 3, "x");
    cout << "运行时间 = " << double(end - start)/CLOCKS_PER_SEC << " s\n";

    // 迭代法，不同精度
    cout << "\n迭代法（高斯-赛德尔）不同精度下的表现（最大迭代次数 10000）：\n";
    double tolerances[] = {1e-3, 1e-6, 1e-9};
    for (int t = 0; t < 3; ++t) {
        double tol = tolerances[t];
        double x_iter[3];
        int iter;
        start = clock();
        bool converged = gaussSeidel(A_eq, b_eq, x_iter, 3, tol, 10000, iter);
        end = clock();
        double elapsed = double(end - start)/CLOCKS_PER_SEC;
        cout << "精度 " << tol << "：";
        if (converged)
            cout << "收敛 (迭代 " << iter << " 次), ";
        else
            cout << "未收敛 (已达 " << iter << " 次), ";
        printVector(x_iter, 3, "x");
        cout << "        耗时 = " << elapsed << " s\n";
    }

    freeMatrix(A_eq, 3);

    // 随机生成一个方程组进行测试（确保迭代法收敛：强制对角占优）
    cout << "\n===== 随机生成方程组的测试 (维度可在此修改, 此处用 5 阶) =====\n";
    int n_rand = 5;
    double** Ar = allocMatrix(n_rand);
    randFillMatrix(Ar, n_rand);
    // 修改矩阵使其严格对角占优，以保证高斯-赛德尔迭代收敛
    for (int i = 0; i < n_rand; ++i) {
        double rowSum = 0.0;
        for (int j = 0; j < n_rand; ++j)
            if (j != i) rowSum += fabs(Ar[i][j]);
        if (fabs(Ar[i][i]) < rowSum)
            Ar[i][i] = rowSum + 1.0;   // 简单的强制占优
    }
    double* br = new double[n_rand];
    randFillVector(br, n_rand);

    cout << "随机矩阵 A (" << n_rand << "x" << n_rand << "):\n";
    printMatrix(Ar, n_rand);
    cout << "随机向量 b:\n";
    printVector(br, n_rand, "b");

    double* xRandDir = new double[n_rand];
    start = clock();
    directSolve(Ar, br, xRandDir, n_rand);
    end = clock();
    cout << "\n直接法解: ";
    printVector(xRandDir, n_rand, "x");
    cout << "耗时 = " << double(end - start)/CLOCKS_PER_SEC << " s\n";

    cout << "\n迭代法（高斯-赛德尔）不同精度比较:\n";
    for (int t = 0; t < 3; ++t) {
        double tol = tolerances[t];
        double* xRandIter = new double[n_rand];
        int iter;
        start = clock();
        bool converged = gaussSeidel(Ar, br, xRandIter, n_rand, tol, 50000, iter);
        end = clock();
        double elapsed = double(end - start)/CLOCKS_PER_SEC;
        cout << "精度 " << tol << "：";
        if (converged)
            cout << "收敛 (迭代 " << iter << " 次), ";
        else
            cout << "未收敛 (已达 " << iter << " 次), ";
        printVector(xRandIter, n_rand, "x");
        cout << "        耗时 = " << elapsed << " s\n";
        delete[] xRandIter;
    }

    delete[] xRandDir;
    delete[] br;
    freeMatrix(Ar, n_rand);

    cout << "\n==================== 程序结束 ====================\n";
    return 0;
}
