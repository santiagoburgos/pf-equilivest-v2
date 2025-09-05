#ifndef LINEAR_MODEL_H
#define LINEAR_MODEL_H

#include "linear_model_final.h"

class LinearModel {
private:
    int inputLength;
    int predictionLength;

public:
    LinearModel(int inputLength, int predictionLength) {
        this->inputLength = inputLength;
        this->predictionLength = predictionLength;
    }

    void scaleData(const float *data, const float *mean, const float *scale, int length, float *scaledData) {
        for (int i = 0; i < length; i++) {
            scaledData[i] = (data[i] - mean[i]) / scale[i];
        }
    }

    void unscaleData(const float *scaledData, const float *mean, const float *scale, int length, float *data) {
        for (int i = 0; i < length; i++) {
            data[i] = (scaledData[i] * scale[i]) + mean[i];
        }
    }

    void predict(const float *scaledInput, float *output) {
        for (int index = 0; index < this->predictionLength; index++)
        {
          const float *coeffs = coefficients[index];
          float intercept = intercepts[index];
          output[index] = intercept;
          for (int j = 0; j < this->inputLength; j++) {
            output[index] += scaledInput[j] * coeffs[index * inputLength + j];
          }

        }
    }

};

#endif
