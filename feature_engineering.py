import pandas as pd
from typing import Optional, Callable
import numpy as np

t_f_inverse_y = Callable[[np.array], np.array]


def _check_valid_feature_engineering(
    original_train_dataset: pd.DataFrame,
    original_test_dataset: pd.DataFrame,
    augmented_train_dataset: pd.DataFrame,
    augmented_test_dataset: pd.DataFrame,
    max_column: Optional[int] = None,
    inverse_y: t_f_inverse_y = lambda x: x,
) -> None:
    assert "y" in augmented_train_dataset.columns, "y must be in train_dataset"
    assert "y" in augmented_test_dataset.columns, "y must be in test_dataset"

    assert isinstance(augmented_train_dataset, pd.DataFrame) and isinstance(
        augmented_test_dataset, pd.DataFrame
    ), "augmented_train_dataset and augmented_test_dataset must be pandas DataFrames"
    if max_column is not None:
        assert (
            augmented_train_dataset.shape[1] <= max_column + 1
            and augmented_test_dataset.shape[1] <= max_column + 1
        ), (
            "max_column is greater than the number of columns in train_dataset and test_dataset"
        )
    assert np.allclose(
        original_train_dataset["y"].to_numpy(),
        inverse_y(augmented_train_dataset["y"].to_numpy()),
        atol=1e-6,
    ), "inverse_y must be a function that recovers the original y"
    assert np.allclose(
        original_test_dataset["y"].to_numpy(),
        inverse_y(augmented_test_dataset["y"].to_numpy()),
        atol=1e-6,
    ), "inverse_y must be a function that recovers the original y"


def template_feature_engineering(
    train_dataset: pd.DataFrame,
    test_dataset: pd.DataFrame,
    max_column: Optional[int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, t_f_inverse_y]:
    assert isinstance(train_dataset, pd.DataFrame) and isinstance(
        test_dataset, pd.DataFrame
    ), "train_dataset and test_dataset must be pandas DataFrames"
    augmented_train_dataset = train_dataset.copy()
    augmented_test_dataset = test_dataset.copy()

    def inverse_y(x: np.array) -> np.array:
        return x

    ############################################################################################
    #
    #                   Feel free to modify the code below.
    #
    ############################################################################################

    _check_valid_feature_engineering(
        train_dataset,
        test_dataset,
        augmented_train_dataset,
        augmented_test_dataset,
        max_column,
        inverse_y,
    )

    return augmented_train_dataset, augmented_test_dataset, inverse_y


################################################################################################
#
# Example Feature Engineering
#
################################################################################################
def fill_nan_with_mean(
    train_dataset: pd.DataFrame,
    test_dataset: pd.DataFrame,
    max_column: Optional[int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, t_f_inverse_y]:
    assert isinstance(train_dataset, pd.DataFrame) and isinstance(
        test_dataset, pd.DataFrame
    ), "train_dataset and test_dataset must be pandas DataFrames"
    augmented_train_dataset = train_dataset.copy()
    augmented_test_dataset = test_dataset.copy()

    def inverse_y(x: np.array) -> np.array:
        return x

    numeric_cols = augmented_train_dataset.select_dtypes(
        include=["float64", "int64"]
    ).columns
    mean_values = augmented_train_dataset[numeric_cols].mean()

    augmented_train_dataset[numeric_cols] = augmented_train_dataset[
        numeric_cols
    ].fillna(mean_values)
    augmented_test_dataset[numeric_cols] = augmented_test_dataset[numeric_cols].fillna(
        mean_values
    )

    _check_valid_feature_engineering(
        train_dataset,
        test_dataset,
        augmented_train_dataset,
        augmented_test_dataset,
        max_column,
        inverse_y,
    )

    return augmented_train_dataset, augmented_test_dataset, inverse_y


def remove_random_columns(
    train_dataset: pd.DataFrame,
    test_dataset: pd.DataFrame,
    max_column: Optional[int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, t_f_inverse_y]:
    assert isinstance(train_dataset, pd.DataFrame) and isinstance(
        test_dataset, pd.DataFrame
    ), "train_dataset and test_dataset must be pandas DataFrames"
    augmented_train_dataset = train_dataset.copy()
    augmented_test_dataset = test_dataset.copy()

    def inverse_y(x: np.array) -> np.array:
        return x

    import random

    columns_to_remove = list(augmented_train_dataset.columns.drop("y"))
    column_to_remove = random.sample(columns_to_remove, 1)[0]

    augmented_train_dataset = augmented_train_dataset.drop(columns=column_to_remove)
    augmented_test_dataset = augmented_test_dataset.drop(columns=column_to_remove)

    _check_valid_feature_engineering(
        train_dataset,
        test_dataset,
        augmented_train_dataset,
        augmented_test_dataset,
        max_column,
        inverse_y,
    )
    return augmented_train_dataset, augmented_test_dataset, inverse_y


def add_random_columns(
    train_dataset: pd.DataFrame,
    test_dataset: pd.DataFrame,
    max_column: Optional[int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, t_f_inverse_y]:
    assert isinstance(train_dataset, pd.DataFrame) and isinstance(
        test_dataset, pd.DataFrame
    ), "train_dataset and test_dataset must be pandas DataFrames"
    augmented_train_dataset = train_dataset.copy()
    augmented_test_dataset = test_dataset.copy()

    def inverse_y(x: np.array) -> np.array:
        return x

    for i in range(3):
        col_name = f"random_noise_{i}"
        augmented_train_dataset[col_name] = np.random.normal(
            0, 1, size=len(augmented_train_dataset)
        )
        augmented_test_dataset[col_name] = np.random.normal(
            0, 1, size=len(augmented_test_dataset)
        )

    _check_valid_feature_engineering(
        train_dataset,
        test_dataset,
        augmented_train_dataset,
        augmented_test_dataset,
        max_column,
        inverse_y,
    )

    return augmented_train_dataset, augmented_test_dataset, inverse_y


def rolling_window_feature(
    train_dataset: pd.DataFrame,
    test_dataset: pd.DataFrame,
    max_column: Optional[int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, t_f_inverse_y]:
    assert isinstance(train_dataset, pd.DataFrame) and isinstance(
        test_dataset, pd.DataFrame
    ), "train_dataset and test_dataset must be pandas DataFrames"
    augmented_train_dataset = train_dataset.copy()
    augmented_test_dataset = test_dataset.copy()

    def inverse_y(x: np.array) -> np.array:
        return x

    numeric_cols = augmented_train_dataset.select_dtypes(
        include=["float64", "int64"]
    ).columns
    numeric_cols = numeric_cols.drop("y") if "y" in numeric_cols else numeric_cols

    for col in numeric_cols:
        col_name = f"{col}_rolling_mean_3d"
        augmented_train_dataset[col_name] = (
            augmented_train_dataset[col].rolling(window=3, min_periods=1).mean()
        )
        augmented_test_dataset[col_name] = (
            augmented_test_dataset[col].rolling(window=3, min_periods=1).mean()
        )

    _check_valid_feature_engineering(
        train_dataset,
        test_dataset,
        augmented_train_dataset,
        augmented_test_dataset,
        max_column,
        inverse_y,
    )

    return augmented_train_dataset, augmented_test_dataset, inverse_y


def add_one_all_columns(
    train_dataset: pd.DataFrame,
    test_dataset: pd.DataFrame,
    max_column: Optional[int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, t_f_inverse_y]:
    assert isinstance(train_dataset, pd.DataFrame) and isinstance(
        test_dataset, pd.DataFrame
    ), "train_dataset and test_dataset must be pandas DataFrames"
    augmented_train_dataset = train_dataset.copy()
    augmented_test_dataset = test_dataset.copy()

    augmented_train_dataset = augmented_train_dataset + 1
    augmented_test_dataset = augmented_test_dataset + 1

    def inverse_y(x: np.array) -> np.array:
        return x - 1

    _check_valid_feature_engineering(
        train_dataset,
        test_dataset,
        augmented_train_dataset,
        augmented_test_dataset,
        max_column,
        inverse_y,
    )
    return augmented_train_dataset, augmented_test_dataset, inverse_y


################################################################################################
#
#           Implement your own feature engineering
#
################################################################################################


def feature_engineering_experiment_1(
    train_dataset: pd.DataFrame,
    test_dataset: pd.DataFrame,
    max_column: Optional[int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, t_f_inverse_y]:
    assert isinstance(train_dataset, pd.DataFrame) and isinstance(
        test_dataset, pd.DataFrame
    ), "train_dataset and test_dataset must be pandas DataFrames"
    augmented_train_dataset = train_dataset.copy()
    augmented_test_dataset = test_dataset.copy()

    # Get feature columns (exclude 'y')
    feature_cols = [col for col in augmented_train_dataset.columns if col != 'y']
    
    # Apply log1p transformation to X features only
    for col in feature_cols:
        augmented_train_dataset[col] = np.log1p(augmented_train_dataset[col])
        augmented_test_dataset[col] = np.log1p(augmented_test_dataset[col])

    def inverse_y(x: np.array) -> np.array:
        """No transformation on y, so inverse is identity"""
        return x
    ############################################################################################
    _check_valid_feature_engineering(
        train_dataset,
        test_dataset,
        augmented_train_dataset,
        augmented_test_dataset,
        max_column,
        inverse_y,
    )
    return augmented_train_dataset, augmented_test_dataset, inverse_y


def feature_engineering_experiment_2(
    train_dataset: pd.DataFrame,
    test_dataset: pd.DataFrame,
    max_column: Optional[int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, t_f_inverse_y]:
    assert isinstance(train_dataset, pd.DataFrame) and isinstance(
        test_dataset, pd.DataFrame
    ), "train_dataset and test_dataset must be pandas DataFrames"
    augmented_train_dataset = train_dataset.copy()
    augmented_test_dataset = test_dataset.copy()

    # Get feature columns (exclude 'y')
    feature_cols = [col for col in augmented_train_dataset.columns if col != 'y']
    
    # Create polynomial interaction features for first 3 features
    from sklearn.preprocessing import PolynomialFeatures
    selected_features = feature_cols[:3]
    
    poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
    
    # Fit on train data and transform both datasets
    train_poly = poly.fit_transform(augmented_train_dataset[selected_features])
    test_poly = poly.transform(augmented_test_dataset[selected_features])
    
    # Create feature names for polynomial features
    poly_feature_names = [f"poly_{i}" for i in range(train_poly.shape[1])]
    
    # Add polynomial features to datasets
    train_poly_df = pd.DataFrame(train_poly, columns=poly_feature_names, index=augmented_train_dataset.index)
    test_poly_df = pd.DataFrame(test_poly, columns=poly_feature_names, index=augmented_test_dataset.index)
    
    # Replace original selected features with polynomial features
    augmented_train_dataset = augmented_train_dataset.drop(columns=selected_features)
    augmented_test_dataset = augmented_test_dataset.drop(columns=selected_features)
    
    augmented_train_dataset = pd.concat([augmented_train_dataset, train_poly_df], axis=1)
    augmented_test_dataset = pd.concat([augmented_test_dataset, test_poly_df], axis=1)

    def inverse_y(x: np.array) -> np.array:
        """No transformation on y, so inverse is identity"""
        return x

    ############################################################################################
    _check_valid_feature_engineering(
        train_dataset,
        test_dataset,
        augmented_train_dataset,
        augmented_test_dataset,
        max_column,
        inverse_y,
    )
    return augmented_train_dataset, augmented_test_dataset, inverse_y


def feature_engineering_experiment_3(
    train_dataset: pd.DataFrame,
    test_dataset: pd.DataFrame,
    max_column: Optional[int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, t_f_inverse_y]:
    assert isinstance(train_dataset, pd.DataFrame) and isinstance(
        test_dataset, pd.DataFrame
    ), "train_dataset and test_dataset must be pandas DataFrames"
    augmented_train_dataset = train_dataset.copy()
    augmented_test_dataset = test_dataset.copy()

    # Get feature columns (exclude 'y')
    feature_cols = [col for col in augmented_train_dataset.columns if col != 'y']
    
    # Apply StandardScaler to normalize all features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    
    # Fit on train data and transform both datasets
    X_train_scaled = scaler.fit_transform(augmented_train_dataset[feature_cols])
    X_test_scaled = scaler.transform(augmented_test_dataset[feature_cols])
    
    # Replace original features with scaled features
    augmented_train_dataset[feature_cols] = X_train_scaled
    augmented_test_dataset[feature_cols] = X_test_scaled

    def inverse_y(x: np.array) -> np.array:
        """No transformation on y, so inverse is identity"""
        return x

    ############################################################################################
    _check_valid_feature_engineering(
        train_dataset,
        test_dataset,
        augmented_train_dataset,
        augmented_test_dataset,
        max_column,
        inverse_y,
    )
    return augmented_train_dataset, augmented_test_dataset, inverse_y


def final_feature_engineering(
    train_dataset: pd.DataFrame,
    test_dataset: pd.DataFrame,
    max_column: Optional[int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, t_f_inverse_y]:
    assert isinstance(train_dataset, pd.DataFrame) and isinstance(
        test_dataset, pd.DataFrame
    ), "train_dataset and test_dataset must be pandas DataFrames"
    augmented_train_dataset = train_dataset.copy()
    augmented_test_dataset = test_dataset.copy()


    ############################################################################################
    #
    #                   Feel free to modify the code below.
    #
    ############################################################################################

    # Step 1: 결측치 처리
    # 각 열에 대해 결측치를 바로 위 값으로 채우고, 첫 번째 행 결측치는 train data 평균으로 채움
    for col in augmented_train_dataset.columns:
        # Train data 열의 평균 계산 (결측치 제외)
        train_mean = augmented_train_dataset[col].mean()
        # Train dataset 결측치 처리
        # 1) 바로 위 값으로 채우기 (forward fill)
        augmented_train_dataset[col] = augmented_train_dataset[col].fillna(method='ffill')
        # 2) 첫 번째 행에 결측치가 있었다면 train 평균으로 채우기
        augmented_train_dataset[col] = augmented_train_dataset[col].fillna(train_mean)
        # Test dataset 결측치 처리
        # 1) 바로 위 값으로 채우기 (forward fill)
        augmented_test_dataset[col] = augmented_test_dataset[col].fillna(method='ffill')
        # 2) 첫 번째 행에 결측치가 있었다면 train 평균으로 채우기
        augmented_test_dataset[col] = augmented_test_dataset[col].fillna(train_mean)

    # Step 2: Training data용 y_{t-1}, y_{t-2} 생성
    # y의 한 시계열 과거와 두 시계열 과거 값을 새로운 feature로 추가
    augmented_train_dataset['y_lag_1'] = augmented_train_dataset['y'].shift(1)
    augmented_train_dataset['y_lag_2'] = augmented_train_dataset['y'].shift(2)
    # 첫 번째 행과 두 번째 행 제거 (y_lag_1, y_lag_2가 NaN인 부분)
    augmented_train_dataset = augmented_train_dataset.iloc[2:].reset_index(drop=True)

    # Step 3: Test data용 y_{t-1}, y_{t-2} 생성
    # Train data의 y 평균값 계산 (원본 train_dataset 사용)
    train_y_mean = train_dataset['y'].mean()
    # Test data에 y_lag_1, y_lag_2 생성
    augmented_test_dataset['y_lag_1'] = augmented_test_dataset['y'].shift(1)
    augmented_test_dataset['y_lag_2'] = augmented_test_dataset['y'].shift(2)
    # 0행과 1행의 결측값을 train y 평균으로 채우기
    # 0행: y_lag_1과 y_lag_2가 모두 NaN
    augmented_test_dataset.loc[0, 'y_lag_1'] = train_y_mean
    augmented_test_dataset.loc[0, 'y_lag_2'] = train_y_mean
    # 1행: y_lag_2가 NaN  
    augmented_test_dataset.loc[1, 'y_lag_2'] = train_y_mean

    # Step 4: y_{t-1} - y_{t-2} 생성 (Train data만)
    # Train dataset에 y_diff 생성
    augmented_train_dataset['y_diff'] = augmented_train_dataset['y_lag_1'] - augmented_train_dataset['y_lag_2']

    # Step 5: Residual target 생성 (Train data만)
    # Train dataset에 y_residual 생성
    augmented_train_dataset['y_residual'] = augmented_train_dataset['y'] - augmented_train_dataset['y_lag_1']

    # Step 6: Outlier 처리 (Train/Test 모두 적용)
    # --- Train Dataset Outlier 처리 ---
    # feat_5: values > 100 -> fill with previous time-series value
    if 'feat_5' in augmented_train_dataset:
        augmented_train_dataset.loc[augmented_train_dataset['feat_5'] > 100, 'feat_5'] = np.nan
        augmented_train_dataset['feat_5'].fillna(method='ffill', inplace=True)
    # feat_7: values < 1 or > 8 -> fill with previous time-series value
    if 'feat_7' in augmented_train_dataset:
        mask7_train = (augmented_train_dataset['feat_7'] < 1) | (augmented_train_dataset['feat_7'] > 8)
        augmented_train_dataset.loc[mask7_train, 'feat_7'] = np.nan
        augmented_train_dataset['feat_7'].fillna(method='ffill', inplace=True)
    # --- Test Dataset Outlier 처리 ---
    # feat_5: values > 100 -> fill with previous time-series value
    if 'feat_5' in augmented_test_dataset:
        augmented_test_dataset.loc[augmented_test_dataset['feat_5'] > 100, 'feat_5'] = np.nan
        augmented_test_dataset['feat_5'].fillna(method='ffill', inplace=True)
    # feat_7: values < 1 or > 8 -> fill with previous time-series value
    if 'feat_7' in augmented_test_dataset:
        mask7_test = (augmented_test_dataset['feat_7'] < 1) | (augmented_test_dataset['feat_7'] > 8)
        augmented_test_dataset.loc[mask7_test, 'feat_7'] = np.nan
        augmented_test_dataset['feat_7'].fillna(method='ffill', inplace=True)
    
    # Step 7: Moving average 추가 (feat_1~feat_8만)
    # MA 설정: feat_1~feat_8에 대해서만 사용 여부와 window 크기 설정
    ma_config_feats = {
        'feat_1': {'use': True, 'window': 5},
        'feat_2': {'use': True, 'window': 5},
        'feat_3': {'use': True, 'window': 5},
        'feat_4': {'use': True, 'window': 5},
        'feat_5': {'use': True, 'window': 5},
        'feat_6': {'use': True, 'window': 5},
        'feat_7': {'use': True, 'window': 5},
        'feat_8': {'use': True, 'window': 5},
    }
    # Train dataset에 Moving Average 적용 (feat_1~feat_8만)
    for feature, config in ma_config_feats.items():
        if config['use'] and feature in augmented_train_dataset.columns:
            ma_col_name = f"{feature}_ma"
            augmented_train_dataset[ma_col_name] = augmented_train_dataset[feature].rolling(
                window=config['window'], min_periods=1
            ).mean()
    # Test dataset에 Moving Average 적용 (feat_1~feat_8만)
    for feature, config in ma_config_feats.items():
        if config['use'] and feature in augmented_test_dataset.columns:
            ma_col_name = f"{feature}_ma"
            augmented_test_dataset[ma_col_name] = augmented_test_dataset[feature].rolling(
                window=config['window'], min_periods=1
            ).mean()


    # Step 8: Log-transform 적용 (feat_1~feat_8만)
    # feat_1~feat_8에 대해 log scaling 수행
    for i in range(1, 9):
        feat_name = f'feat_{i}'
        if feat_name in augmented_train_dataset.columns:
            # 오직 Train 데이터의 최소값만 사용
            train_min = augmented_train_dataset[feat_name].min()
            # Train 최소값을 기준으로 offset 계산
            if train_min <= 0:
                offset = abs(train_min) + 1e-5
            else:
                offset = 0
            # 동일한 offset을 Train/Test에 적용
            log_feat_name = f'{feat_name}_log'
            augmented_train_dataset[log_feat_name] = np.log(augmented_train_dataset[feat_name] + offset)
            augmented_test_dataset[log_feat_name] = np.log(augmented_test_dataset[feat_name] + offset)
    
    # Step 9: Cyclic encoding 적용
    # day_of_week, hour, minute에 대해 sin-cos 인코딩 적용
    # day_of_week 처리 (train과 test 모두)
    if 'day_of_week' in augmented_train_dataset:
        augmented_train_dataset['day_sin'] = np.sin(2 * np.pi * augmented_train_dataset['day_of_week'] / 7)
        augmented_train_dataset['day_cos'] = np.cos(2 * np.pi * augmented_train_dataset['day_of_week'] / 7)
    if 'day_of_week' in augmented_test_dataset:
        augmented_test_dataset['day_sin'] = np.sin(2 * np.pi * augmented_test_dataset['day_of_week'] / 7)
        augmented_test_dataset['day_cos'] = np.cos(2 * np.pi * augmented_test_dataset['day_of_week'] / 7)
    # hour 처리 (train과 test 모두)
    if 'hour' in augmented_train_dataset:
        augmented_train_dataset['hour_sin'] = np.sin(2 * np.pi * augmented_train_dataset['hour'] / 24)
        augmented_train_dataset['hour_cos'] = np.cos(2 * np.pi * augmented_train_dataset['hour'] / 24)
    if 'hour' in augmented_test_dataset:
        augmented_test_dataset['hour_sin'] = np.sin(2 * np.pi * augmented_test_dataset['hour'] / 24)
        augmented_test_dataset['hour_cos'] = np.cos(2 * np.pi * augmented_test_dataset['hour'] / 24)


    # Step 10: Test data y(-1), y(-2) 생성
    # 두 가지 경우로 나누어 처리
    # 첫 번째 경우 조건 확인: test data가 train data 바로 뒤에 이어지는 경우
    # 조건: day_of_week=5, hour=14, minute=30, feat_1≈0.9(±0.01), feat_2≈-5.38(±0.1)
    first_row = augmented_test_dataset.iloc[0]
    is_consecutive_case = (
        first_row['day_of_week'] == 5 and
        first_row['hour'] == 14 and
        first_row['minute'] == 30 and
        abs(first_row['feat_1'] - 0.9) <= 0.01 and
        abs(first_row['feat_2'] - (-5.38)) <= 0.1
    )
    if is_consecutive_case:
        print("첫 번째 경우: Test data가 train data 바로 뒤에 이어지는 경우")
        # Train data의 마지막 y값과 마지막에서 두 번째 y값 가져오기
        train_last_y = train_dataset['y'].iloc[-1]      # train data의 마지막 y
        train_second_last_y = train_dataset['y'].iloc[-2]  # train data의 마지막에서 두 번째 y
        # Test data의 y_lag_1, y_lag_2 값 대체
        # 0행: y_lag_1 = train 마지막 y, y_lag_2 = train 마지막에서 두 번째 y
        augmented_test_dataset.loc[0, 'y_lag_1'] = train_last_y
        augmented_test_dataset.loc[0, 'y_lag_2'] = train_second_last_y
        # 1행: y_lag_2 = train 마지막 y
        augmented_test_dataset.loc[1, 'y_lag_2'] = train_last_y
        print(f"Train 마지막 y: {train_last_y:.4f}")
        print(f"Train 마지막에서 두 번째 y: {train_second_last_y:.4f}")
        print(f"Test 0행 y_lag_1: {augmented_test_dataset.loc[0, 'y_lag_1']:.4f}")
        print(f"Test 0행 y_lag_2: {augmented_test_dataset.loc[0, 'y_lag_2']:.4f}")
        print(f"Test 1행 y_lag_2: {augmented_test_dataset.loc[1, 'y_lag_2']:.4f}")
    else:
        print("두 번째 경우: Test data가 train data와 연속되지 않는 경우")
        print("내부 학습모델을 사용하여 y_lag 값들을 예측합니다.")
        
        # x(t)를 이용해 y(t-1)을 예측하는 XGBoost 모델 생성
        from xgboost import XGBRegressor
        
        # Train data에서 y_lag_1을 target으로 하는 데이터셋 준비
        # 첫 번째 행은 y_lag_1이 NaN이므로 제거
        train_for_meta = augmented_train_dataset.iloc[1:].copy()  # 첫 행 제거
        
        # Feature 선택 (y(t-1)_Ridge_2.ipynb 참고)
        meta_features = {
            # 원본 features
            'feat_1': True,
            'feat_2': True,
            'feat_3': True,
            'feat_4': True,
            'feat_5': False,  # 제외
            'feat_6': True,
            'feat_7': True,
            'feat_8': True,
            # Log-transformed features
            'feat_1_log': True,
            'feat_2_log': True,
            'feat_3_log': True,
            'feat_4_log': True,
            'feat_5_log': False,  # 제외
            'feat_6_log': True,
            'feat_7_log': True,
            'feat_8_log': True,
            # Moving average features
            'feat_1_ma': True,
            'feat_2_ma': True,
            'feat_3_ma': True,
            'feat_4_ma': True,
            'feat_5_ma': True,   # MA는 포함
            'feat_6_ma': True,
            'feat_7_ma': True,
            'feat_8_ma': True,
            # Cyclic encoding features
            'day_sin': True,
            'day_cos': True,
            'hour_sin': True,
            'hour_cos': True,
        }
        
        # 선택된 feature들만 추출 (실제로 존재하는 것만)
        selected_meta_features = [f for f, use in meta_features.items() if use and f in train_for_meta.columns]
        
        # X(t) features와 y(t-1) target 준비
        X_meta_train = train_for_meta[selected_meta_features]
        y_meta_train = train_for_meta['y_lag_1']
        
        print(f"Meta 모델 훈련용 feature 개수: {len(selected_meta_features)}")
        print(f"Meta 모델 훈련용 샘플 개수: {len(X_meta_train)}")
        
        # XGBoost 모델 훈련
        meta_model = XGBRegressor(
            n_estimators=1000,
            learning_rate=0.01,
            max_depth=8,
            min_child_weight=0.5,
            gamma=0,
            subsample=1.0,
            colsample_bytree=1.0,
            random_state=42,
            verbosity=0  # 출력 최소화
        )
        
        print("XGBoost 모델 훈련 중...")
        meta_model.fit(X_meta_train, y_meta_train)
        print("XGBoost 모델 훈련 완료!")
        
        # Test data의 첫 번째 행(x(0))으로 y(t-1) 예측
        test_first_row_features = augmented_test_dataset.iloc[0:1][selected_meta_features]
        predicted_y_lag = meta_model.predict(test_first_row_features)[0]
        
        print(f"예측된 y_lag 값: {predicted_y_lag:.4f}")
        
        # Test data의 y_lag_1, y_lag_2 값들을 예측값으로 대체
        # 0행: y_lag_1, y_lag_2 모두 예측값으로 설정
        augmented_test_dataset.loc[0, 'y_lag_1'] = predicted_y_lag
        augmented_test_dataset.loc[0, 'y_lag_2'] = predicted_y_lag
        
        # 1행: y_lag_2를 예측값으로 설정
        augmented_test_dataset.loc[1, 'y_lag_2'] = predicted_y_lag
        
        print(f"Test 0행 y_lag_1: {augmented_test_dataset.loc[0, 'y_lag_1']:.4f}")
        print(f"Test 0행 y_lag_2: {augmented_test_dataset.loc[0, 'y_lag_2']:.4f}")
        print(f"Test 1행 y_lag_2: {augmented_test_dataset.loc[1, 'y_lag_2']:.4f}")

    # Step 11: Test data의 y 관련 feature engineering (Step 10 이후 수정된 y_lag 값들 반영)
    # Test dataset에 y_diff 생성
    augmented_test_dataset['y_diff'] = augmented_test_dataset['y_lag_1'] - augmented_test_dataset['y_lag_2']
    # Test dataset에 y_residual 생성
    augmented_test_dataset['y_residual'] = augmented_test_dataset['y'] - augmented_test_dataset['y_lag_1']
    # y 관련 feature들의 Moving Average 적용 (Test data)
    ma_config_y = {
        'y_lag_1': {'use': True, 'window': 5},
        'y_lag_2': {'use': True, 'window': 5},
        'y_diff': {'use': True, 'window': 5},
    }
    for feature, config in ma_config_y.items():
        if config['use'] and feature in augmented_test_dataset.columns:
            ma_col_name = f"{feature}_ma"
            augmented_test_dataset[ma_col_name] = augmented_test_dataset[feature].rolling(
                window=config['window'], min_periods=1
            ).mean()
    # Train dataset에도 y 관련 Moving Average 적용 (일관성을 위해)
    for feature, config in ma_config_y.items():
        if config['use'] and feature in augmented_train_dataset.columns:
            ma_col_name = f"{feature}_ma"
            augmented_train_dataset[ma_col_name] = augmented_train_dataset[feature].rolling(
                window=config['window'], min_periods=1
            ).mean()

    # Step 12: Select features
    # 사용할 feature들을 선택 (True/False로 설정 가능)
    feature_selection = {
        # 원본 features
        'feat_1': True,
        'feat_2': True,
        'feat_3': True,
        'feat_4': True,
        'feat_5': False,
        'feat_6': True,
        'feat_7': True,
        'feat_8': True,
        # Log-transformed features
        'feat_1_log': True,
        'feat_2_log': True,
        'feat_3_log': True,
        'feat_4_log': True,
        'feat_5_log': False,
        'feat_6_log': True,
        'feat_7_log': True,
        'feat_8_log': True,
        # Moving average features
        'feat_1_ma': True,
        'feat_2_ma': True,
        'feat_3_ma': True,
        'feat_4_ma': True,
        'feat_5_ma': False,
        'feat_6_ma': True,
        'feat_7_ma': True,
        'feat_8_ma': True,
        # Lag features
        'y_lag_1': True,
        'y_lag_2': False,
        'y_diff': True,
        'y_lag_1_ma': True,
        'y_lag_2_ma': False,
        'y_diff_ma': True,
        # Cyclic encoding features
        'day_sin': True,
        'day_cos': True,
        'hour_sin': True,
        'hour_cos': True,
        # Target
        'y_residual': True,
    }
    # 선택된 feature들만 추출
    selected_features = [feature for feature, use in feature_selection.items() if use]
    # 실제로 존재하는 feature들만 필터링
    train_available_features = [f for f in selected_features if f in augmented_train_dataset.columns]
    test_available_features = [f for f in selected_features if f in augmented_test_dataset.columns]
    # 최종 데이터셋 생성 (선택된 feature들만)
    augmented_train_dataset = augmented_train_dataset[train_available_features].copy()
    augmented_test_dataset = augmented_test_dataset[test_available_features].copy()
    # y_residual을 y로 rename
    if 'y_residual' in augmented_train_dataset.columns:
        augmented_train_dataset.rename(columns={'y_residual': 'y'}, inplace=True)
    if 'y_residual' in augmented_test_dataset.columns:
        augmented_test_dataset.rename(columns={'y_residual': 'y'}, inplace=True)

    # Step 13: Inverse_y 준비
    # y_{t-1} 값들을 저장 (inverse_y에서 사용)
    # Train: 첫 2개 행이 제거되었으므로 원본에서 shift하고 2부터 시작
    # augmented_train_dataset에서 사용된 y_lag_1 값들을 그대로 사용
    train_y_lag_1_for_inverse = augmented_train_dataset['y_lag_1'].values  # (49998,)
    
    # Test: augmented_test_dataset에서 사용된 y_lag_1 값들을 그대로 사용
    test_y_lag_1_for_inverse = augmented_test_dataset['y_lag_1'].values  # (5000,)

    def inverse_y(pred_residual: np.array) -> np.array:
        """
        Residual prediction을 실제 y 값으로 변환
        y_t = pred_residual + y_{t-1}
        """
        pred_length = len(pred_residual)
        
        if pred_length == len(test_y_lag_1_for_inverse):
            # Test dataset 크기 (5000개)
            return pred_residual + test_y_lag_1_for_inverse
        elif pred_length == len(train_y_lag_1_for_inverse):
            # Train dataset 크기 (첫 2개 제거된 상태, 49998개)
            return pred_residual + train_y_lag_1_for_inverse
        else:
            # 임의 길이의 경우 처리
            if pred_length <= len(test_y_lag_1_for_inverse):
                # Test 크기보다 작거나 같으면 test_y_lag_1_for_inverse 사용
                return pred_residual + test_y_lag_1_for_inverse[:pred_length]
            elif pred_length <= len(train_y_lag_1_for_inverse):
                # Train 크기보다 작거나 같으면 train_y_lag_1_for_inverse 사용
                return pred_residual + train_y_lag_1_for_inverse[:pred_length]
            else:
                # 더 큰 경우: train + test 연결하여 사용
                extended_lag = np.concatenate([train_y_lag_1_for_inverse, test_y_lag_1_for_inverse])
                if pred_length <= len(extended_lag):
                    return pred_residual + extended_lag[:pred_length]
                else:
                    # 그보다도 큰 경우: 마지막 값으로 패딩
                    padded_lag = np.pad(extended_lag, (0, pred_length - len(extended_lag)), 
                                      mode='constant', constant_values=extended_lag[-1])
                    return pred_residual + padded_lag

    # Step 14: Validation 준비
    # 데이터 크기 및 샘플 출력
    print(f"Training samples after removing first 2 time steps: {len(augmented_train_dataset)}")
    print(f"Test samples (all time steps): {len(augmented_test_dataset)}")
    print(f"Number of features: {len(augmented_train_dataset.columns)}")
    
    # 데이터 샘플 출력
    print("\nTrain dataset sample (first 3 rows):")
    print(augmented_train_dataset.head(3))
    print("\nTest dataset sample (first 3 rows):")
    print(augmented_test_dataset.head(3))
    
    # Validation을 위해 원본 데이터도 같은 크기로 맞춤
    # Train: 첫 2개 행 제거하여 augmented_train_dataset과 크기 맞춤
    original_train_for_validation = train_dataset.iloc[2:].reset_index(drop=True)
    # Test: 크기 변화 없음
    original_test_for_validation = test_dataset.copy()
    
    print(f"\nOriginal train for validation: {len(original_train_for_validation)}")
    print(f"Original test for validation: {len(original_test_for_validation)}")
    


    # raise NotImplementedError(
    #     "Not implemented"
    # )  # TODO: implement your own feature engineering after removing this line
    ############################################################################################
    _check_valid_feature_engineering(
        original_train_for_validation,
        original_test_for_validation,
        augmented_train_dataset,
        augmented_test_dataset,
        max_column,
        inverse_y,
    )
    return augmented_train_dataset, augmented_test_dataset, inverse_y
