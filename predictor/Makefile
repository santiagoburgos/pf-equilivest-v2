CONFIG_FILE ?= config.json
PREDICTOR ?= XGBoost
SOURCE ?= csv
CSV_FILE ?= ./columns/simulated.csv

all: train predict


train:
	@echo "Running $(PREDICTOR)Trainer..."
	PYTHONPATH=./ python ./trainers/train.py --config_file $(CONFIG_FILE) --trainer $(PREDICTOR)

predict:
	@echo "Predicting with $(PREDICTOR) using $(SOURCE)..."
	PYTHONPATH=./ python ./predictors/predict.py --config_file $(CONFIG_FILE) --predictor $(PREDICTOR) --source $(SOURCE) --csv_file $(CSV_FILE)

calculate_metrics:
	@echo "Calculating metrics with $(PREDICTOR)..."
	PYTHONPATH=./ python ./predictors/calculate_metrics.py --config_file $(CONFIG_FILE) --predictor $(PREDICTOR) --csv_file $(CSV_FILE)

compare:
	PYTHONPATH=./ python ./predictors/comparing_predictions.py --config_file $(CONFIG_FILE)

compare_models:
	PYTHONPATH=./ python ./predictors/comparing_models.py --config_file $(CONFIG_FILE)


compare_models_custom:
	PYTHONPATH=./ python ./predictors/comparing_models_custom_metrics.py --config_file $(CONFIG_FILE)

predict_fall: 
	PYTHONPATH=./ python ./predictors/predict_fall.py --config_file $(CONFIG_FILE)

server:
	PYTHONPATH=./ python ./predictors/server.py --config_file $(CONFIG_FILE)

clean:
	@echo "Cleaning up saved models and scalers..."
	rm -rf ./saved_models/*

.PHONY: all train predict clean
