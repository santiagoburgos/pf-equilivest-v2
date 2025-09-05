#ifndef METRICS_H
#define METRICS_H

#include <Arduino.h>
#include <math.h>

float computeRMSE(float real[], float pred[], int size) {
    float sum = 0;
    for (int i = 0; i < size; i++) {
        float diff = real[i] - pred[i];
        sum += diff * diff;
    }
    return sqrt(sum / size);
}

float computeCurvature(float y[], int size) {
    float sum = 0;
    for (int i = 1; i < size - 1; i++) {
        float dy1 = y[i] - y[i - 1];
        float dy2 = y[i + 1] - y[i];
        sum += abs(dy2 - dy1);
    }
    return sum / (size - 2);
}

float computeSlope(float y[], int size) {
    return (y[size - 1] - y[0]) / (size - 1);
}

float determineFall(float rmse, float slope, float curvature) {
    float weight_rmse = 0.1;
    float weight_slope = 0.8;
    float weight_curvature = 0.1;
    return (rmse * weight_rmse) + (abs(slope) * weight_slope) + (curvature * weight_curvature);
}

#endif
