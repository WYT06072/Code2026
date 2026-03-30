from torch.utils.data import DataLoader
from trainTest.datasets.common_dataset_utils import (get_dl_datasets_of_repeated_experiments,
                                                     get_dl_datasets_of_cross_validation, MyDataset)
from utils.common_params import *


def get_dl_datasets(file_name, data_name: str, label_name: str):
    with open(file_name, 'rb') as f:
        data = np.load(f)[data_name]
        labels = np.load(f)[label_name]
    data_expanded = np.expand_dims(data, axis=1)

    print('原始数据: ', data.shape, ', 扩展维度后的数据: ', data_expanded.shape, ', 标签的形状: ', labels.shape)

    if partitioning_method == 'repeated_experiments':
        all_x_train, all_y_train, all_x_valid, all_y_valid, all_x_test, all_y_test\
            = get_dl_datasets_of_repeated_experiments(data_expanded, labels)
    elif partitioning_method == 'cross_validation':
        all_x_train, all_y_train, all_x_valid, all_y_valid, all_x_test, all_y_test \
            = get_dl_datasets_of_cross_validation(data_expanded, labels)
    else:
        raise ValueError('Unsupported partitioning_method!')

    return all_x_train, all_y_train, all_x_valid, all_y_valid, all_x_test, all_y_test


#def get_dl_dataloaders(X_train, y_train, X_val, y_val, X_test, y_test):# <-- ✅ 这里有修改
    train_dataset = MyDataset(X_train, y_train)
    val_dataset = MyDataset(X_val, y_val)
    test_dataset = MyDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=train_batch, shuffle=True, drop_last=True)
    valid_loader = DataLoader(val_dataset, batch_size=valid_batch, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=test_batch, shuffle=False, drop_last=False)

    return train_loader, valid_loader, test_loader



def get_dl_dataloaders(X_train, y_train, X_val, y_val, X_test, y_test):# <-- ✅ 这里有修改
    train_dataset = MyDataset(X_train, y_train)
    val_dataset = MyDataset(X_val, y_val)
    test_dataset = MyDataset(X_test, y_test)

    # 这里增加了 num_workers 和 pin_memory 参数
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch,
        shuffle=True,
        drop_last=True,
        num_workers=0,        # 增加的部分
        pin_memory=True      # 增加的部分，固定内存，GPU传输时更快
    )

    valid_loader = DataLoader(
        val_dataset,
        batch_size=valid_batch,
        shuffle=False,
        drop_last=False,
        num_workers=0,        # 增加的部分
        pin_memory=True      # 增加的部分
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=test_batch,
        shuffle=False,
        drop_last=False,
        num_workers=0,        # 增加的部分
        pin_memory=True      # 增加的部分
    )

    return train_loader, valid_loader, test_loader


