import argparse
import pickle

from src.util.data_loader import DataLoader
from src.models.iuautosvdpp import IUAutoSVDpp


def readFeature(features_path):
    with open(features_path, "rb") as fp:
        features = pickle.load(fp)
        return features


def main():
    parser = argparse.ArgumentParser(description="IU-AutoSVD++ model experimentation")
    parser.add_argument(
        "--dataset",
        type=str,
        default="ml-100k",
        choices=["ml-100k", "ml-1m"],
        help="Dataset name",
    )
    args = parser.parse_args()

    dataset = args.dataset

    loader = DataLoader()

    if dataset == "ml-100k":
        train_data, test_data = loader.loadMovielens100K()
        item_features = readFeature(
            "features/itemFeatures/itemFeatures_ML_100K_by_CAE.pickle"
        )
        user_features = readFeature(
            "features/userFeatures/userFeatures_ML_100K_by_CAE.pickle"
        )
    elif dataset == "ml-1m":
        train_data, test_data = loader.loadMovielens1M()
        item_features = readFeature(
            "features/itemFeatures/itemFeatures_ML_1M_by_CAE.pickle"
        )
        user_features = readFeature(
            "features/userFeatures/userFeatures_ML_1M_by_CAE.pickle"
        )

    iuautosvd = IUAutoSVDpp(item_features=item_features, user_features=user_features)
    iuautosvd.train(train_data=train_data, test_data=test_data)


if __name__ == "__main__":
    main()
