import os
from torch.utils.data import Dataset
import torch
from dataset.ImageAugmentation import *

def get_id(filename):
    return  filename.split('.')[0]

def getTrain(args,transforms = True):
    with open(os.path.join(args.img_dir,'train.txt'),'r') as f:
        data = [line.strip() for line in f.readlines()]
    train_dataset = PCLTdataset(root = args.img_dir,mode = 'train',data = data,transforms=transforms)
    return train_dataset

def getTest(args,transforms = False):
    with open(os.path.join(args.img_dir,'test.txt'),'r') as f:
        data = [line.strip() for line in f.readlines()]
    test_dataset = PCLTdataset(root = args.img_dir,mode = 'test',data = data,transforms=transforms)
    return test_dataset

class PCLTdataset(Dataset):
    def __init__(self, root, mode, data, transforms=True):
        assert mode in ['train', 'test']
        self.root = root
        self.mode = mode
        self.transforms = transforms
        if self.mode == 'train':
            self.ct_path = [os.path.join(self.root,'train/CT',"{0}_CT{1}".format(img,".png"))
                            for img in data]
            self.edge_path = [os.path.join(self.root,'train/edge',"{0}_mask{1}".format(img,".png"))
                            for img in data]
            self.mask_path = [os.path.join(self.root,'train/mask',"{0}_mask{1}".format(img,".png"))
                            for img in data]
            self.pet_path = [os.path.join(self.root,'train/PET',"{0}_PET{1}".format(img,".png"))
                            for img in data]
        else:
            self.ct_path = [os.path.join(self.root, 'test/CT', "{0}_CT{1}".format(img, ".png"))
                            for img in data]
            self.edge_path = [os.path.join(self.root, 'test/edge', "{0}_mask{1}".format(img, ".png"))
                              for img in data]
            self.mask_path = [os.path.join(self.root, 'test/mask', "{0}_mask{1}".format(img, ".png"))
                              for img in data]
            self.pet_path = [os.path.join(self.root, 'test/PET', "{0}_PET{1}".format(img, ".png"))
                             for img in data]
        assert len(self.ct_path) == len(self.edge_path) == len(self.mask_path) == len(self.pet_path)

    def _read_data(self,pet_path,mask_path,ct_path,edge_path):
        pet = cv2.imread(pet_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        ct = cv2.imread(ct_path, cv2.IMREAD_GRAYSCALE)
        edge = cv2.imread(edge_path, cv2.IMREAD_GRAYSCALE)

        assert (pet is not None), self.pet_path
        assert (mask is not None), self.mask_path
        assert (ct is not None), self.ct_path
        assert (edge is not None), self.edge_path

        return pet, mask, ct, edge

    def _concat_images(self, image1, image2):
        if image1 is not None and image2 is not None:
            img = np.concatenate([image1, image2], 2)
        elif image1 is None and image2 is not None:
            img = image2
        elif image1 is not None and image2 is None:
            img = image1
        else:
            print("[ERROR] Both images are empty.")
            exit(1)
        return img

    def _data_augmentation(self, pet, mask, ct, edge):
        if pet.ndim == 2:
            pet = np.expand_dims(pet, axis=2)
        if ct.ndim == 2:
            ct = np.expand_dims(ct, axis=2)

        if self.transforms :
            img = self._concat_images(pet, ct)
            img, mask,edge = randomShiftScaleRotate(img, mask,edge)
            img, mask,edge = randomHorizontalFlip(img, mask,edge)
            img, mask,edge = randomcrop(img, mask,edge)
        else:
            img = self._concat_images(pet, ct)

        if mask.ndim == 2 :
            mask = np.expand_dims(mask, axis=2)
        if edge.ndim == 2:
            edge = np.expand_dims(edge, axis=2)

        try:
            img = np.array(img, np.float32).transpose(2, 0, 1) / 255.0 * 3.2 - 1.6
            mask = np.array(mask, np.float32).transpose(2, 0, 1) / 255.0
            edge = np.array(edge, np.float32).transpose(2, 0, 1) / 255.0
        except Exception as e:
            print(e)
            print(img.shape, mask.shape,edge.shape)

        edge[edge >= 0.5] = 1
        edge[edge < 0.5] = 0
        mask[mask >= 0.5] = 1
        mask[mask < 0.5] = 0
        return img, mask, edge

    def __getitem__(self, index):
        pet, mask, ct, edge = self._read_data(self.pet_path[index],self.mask_path[index],self.ct_path[index],self.edge_path[index])
        #edge = cv2.dilate(edge, None,iterations=1)
        img, mask, edge = self._data_augmentation(pet, mask, ct, edge)
        img,mask,edge = torch.tensor(img),torch.tensor(mask),torch.tensor(edge)
        return img, mask, edge

    def __len__(self):
        return len(self.pet_path)

    @staticmethod
    def collate_fn(batch):
        images, targets, edges = list(zip(*batch))
        batched_imgs = cat_list(images, fill_value=0)
        batched_targets = cat_list(targets, fill_value=255)
        batched_edges = cat_list(edges, fill_value=255)
        return batched_imgs, batched_targets, batched_edges


def cat_list(images, fill_value=0):
    max_size = tuple(max(s) for s in zip(*[img.shape for img in images]))
    batch_shape = (len(images),) + max_size
    batched_imgs = images[0].new(*batch_shape).fill_(fill_value)
    for img, pad_img in zip(images, batched_imgs):
        pad_img[..., :img.shape[-2], :img.shape[-1]].copy_(img)
    return batched_imgs
