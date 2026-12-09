import os
import random, json
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union, List, Dict

import cv2, numpy as np
import torch, torch.nn.functional as F
from PIL import Image, ImageFilter
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


def get_dataloader(args, 
                   split: str ='train',
                   mean: List[float] = None,
                   std: List[float] = None):
    default_root = Path('samples') if args.dataset_name == 'debug' else Path('datasets') / args.dataset_name
    args.root_dir = str(getattr(args, 'data_root', None) or default_root)

    dataset = CDDataset(args.root_dir,
                        split, 
                        args.input_img_size, 
                        label_transform='norm', 
                        to_tensor=True,
                        mean=(0.48145466, 0.4578275, 0.40821073),
                        std=(0.26862954, 0.26130258, 0.27577711),
                        use_text=args.use_text,
                        dataset_name=args.dataset_name,
                        topk=args.topk
                        )
    
    return DataLoader(dataset,
                      batch_size=args.batch_size if split == 'train' or args.batch_size == 1 else args.batch_size * 4,
                      shuffle=args.shuffle if split == 'train' else False,
                      num_workers=args.num_workers, 
                      drop_last=args.drop_last if split == 'train' else False)



class CDDataset(Dataset):
    def __init__(self, 
                 root_dir: str, 
                 split: str, 
                 img_size: int,
                 label_transform: str ='norm', 
                 to_tensor: bool = True,
                 mean: List[float] = None,
                 std: List[float] = None,
                 use_text: False = bool,
                 dataset_name: str = '',
                 topk: int = 8,):
        self.to_tensor = to_tensor
        self.label_transform = label_transform
        self.split = split

        # 路径处理
        file_path = Path(root_dir) / split / 'list' / f'{split}.txt'
        self.img_name_list = file_path.read_text().splitlines()
        self.pre_img_path_list = ['/'.join([root_dir, split, 'A', img_name])
                                  for img_name in self.img_name_list]
        self.last_img_path_list = ['/'.join([root_dir, split, 'B', img_name])
                                   for img_name in self.img_name_list]
        self.lable_img_path_list = ['/'.join([root_dir, split, 'label', img_name])
                                    for img_name in self.img_name_list]
        # 对图像的变换
        self.augm = CDDataAugmentation(
            img_size=img_size,
            with_random_hflip=True,
            with_scale_random_crop=True,
            with_random_blur=True,
            random_color_tf=True,
            mean = mean,
            std = std,
        ) if split == 'train' else \
            CDDataAugmentation(
                img_size=img_size,
                is_evaluation=True,
                mean = mean,
                std = std,
        )

        # 提示处理
        self.use_text = use_text
        if use_text:
            self.top_k = topk
            with open(Path('./assets/json') / dataset_name / split / 'A.json', "r", encoding="utf-8") as f:
                self.prompt_a_dict = json.load(f)
            
            with open(Path('./assets/json') / dataset_name / split / 'B.json', "r", encoding="utf-8") as f:
                self.prompt_b_dict = json.load(f)
            
            with open('./assets/label2idx.json', 'r', encoding='utf-8') as f:
                self.label2idx = json.load(f)
            
        else:
            self.prompt_a_dict, self.prompt_b_dict = None, None

    def __getitem__(self, index):
        img_name = self.img_name_list[index]
        pre_imgs  = cv2.cvtColor(cv2.imread(self.pre_img_path_list[index]), cv2.COLOR_BGR2RGB)
        last_imgs = cv2.cvtColor(cv2.imread(self.last_img_path_list[index]), cv2.COLOR_BGR2RGB)
        lable_imgs = cv2.imread(self.lable_img_path_list[index], cv2.IMREAD_GRAYSCALE)
        
        if self.label_transform == 'norm':
            lable_imgs = lable_imgs // 255

        [img, img_B], [labels] = self.augm.transform([pre_imgs, last_imgs], [lable_imgs], to_tensor=self.to_tensor)

        if self.use_text:
            # Some released dataset lists use .png while the cached prompt
            # dictionaries use the same stem with a .tif suffix. Resolve the
            # prompt key by exact name first, then by image stem only.
            prompt_name = img_name
            if prompt_name not in self.prompt_a_dict or prompt_name not in self.prompt_b_dict:
                stem = Path(img_name).stem
                candidates = [stem + ext for ext in ('.tif', '.png', '.jpg', '.jpeg')]
                prompt_name = next(
                    (name for name in candidates
                     if name in self.prompt_a_dict and name in self.prompt_b_dict),
                    None,
                )
            if prompt_name is None:
                raise KeyError(f'No prompt entry found for image {img_name}')

            idx_a, sc_a = self._make_prompt(self.prompt_a_dict[prompt_name])
            idx_b, sc_b = self._make_prompt(self.prompt_b_dict[prompt_name])
            return {'pre_imgs': img,
                    'post_imgs': img_B,
                    'labels': labels,
                    'idx_a': idx_a,
                    'idx_b': idx_b,
                    'sc_a': sc_a,
                    'sc_b': sc_b,
                    'img_name': img_name,} 
        
        return {'pre_imgs': img,
                'post_imgs': img_B,
                'labels': labels,
                'img_name': img_name,}

    def __len__(self):
        return len(self.pre_img_path_list)
    
    def _make_prompt(self, sd: Dict[str, Union[float, str]]) -> Tuple[torch.Tensor, torch.Tensor]:
        fixed = os.environ.get("PROMPT_FIXED_IDS", "").strip()
        if fixed:
            ids = [int(x) for x in fixed.split(",") if x.strip()]
            if len(ids) != self.top_k:
                raise ValueError(f"PROMPT_FIXED_IDS must contain K={self.top_k} IDs")
            return torch.tensor(ids, dtype=torch.long), torch.zeros(self.top_k, dtype=torch.float32)
        # Prompt-rank robustness: keep K fixed while selecting from one ranking.
        rank_mode = os.environ.get("PROMPT_RANK_MODE", "top").lower()
        ranked = list(sd.items())
        if rank_mode == "next":
            items = ranked[self.top_k:2 * self.top_k]
        elif rank_mode == "bottom":
            items = ranked[-self.top_k:]
        else:
            items = ranked[:self.top_k]

        names  = [n for n, _ in items]
        # 关键：转成 float
        scores = torch.tensor([float(s) for _, s in items], dtype=torch.float32)

        idxs = torch.tensor([self.label2idx.get(n, -1) for n in names], dtype=torch.long)
        keep = idxs >= 0

        return idxs[keep], scores[keep]                       


class CDDataAugmentation:
    def __init__(
        self,
        img_size: Optional[int],
        with_random_hflip: bool = False,
        with_random_vflip: bool = False,
        with_random_rot: bool = False,
        with_random_crop: bool = False,
        with_scale_random_crop: bool = False,
        with_random_blur: bool = False,
        random_color_tf: bool = False,
        is_evaluation: bool = False,
        mean: List[float] = None,
        std: List[float] = None,
    ) -> None:
        self.img_size = img_size
        self.img_size_dynamic = img_size is None
        self.with_random_hflip = with_random_hflip
        self.with_random_vflip = with_random_vflip
        self.with_random_rot = with_random_rot
        self.with_random_crop = with_random_crop
        self.with_scale_random_crop = with_scale_random_crop
        self.with_random_blur = with_random_blur
        self.random_color_tf = random_color_tf
        self.is_evaluation = is_evaluation
        self.mean = mean
        self.std = std

    def transform(
            self,
            imgs: Sequence[np.ndarray],
            labels: Sequence[np.ndarray],
            to_tensor: bool = True,
            ) -> Tuple[List[Union[Image.Image, torch.Tensor]],
                       List[Union[Image.Image, torch.Tensor]]]:
        imgs = [TF.to_pil_image(img) for img in imgs]
        labels = [TF.to_pil_image(img) for img in labels]
        self.img_size = imgs[0].size[0]

        if self.is_evaluation:
            imgs = [resize_shorter_then_center_crop(img, self.img_size) for img in imgs]
            labels = [resize_shorter_then_center_crop(label, self.img_size, InterpolationMode.NEAREST) for label in labels]
        else:
            if len(labels) != 0 and labels[0].size != (self.img_size, self.img_size):
                labels = [TF.resize(img, [self.img_size, self.img_size], interpolation=Image.NEAREST)
                        for img in labels]

            if self.with_random_hflip and random.random() > 0.5:
                imgs = [TF.hflip(img) for img in imgs]
                labels = [TF.hflip(img) for img in labels]

            if self.with_random_vflip and random.random() > 0.5:
                imgs = [TF.vflip(img) for img in imgs]
                labels = [TF.vflip(img) for img in labels]

            if self.with_random_rot and random.random() > 0.5:
                angle = random.choice([45, 90, 120, 180, 270])
                imgs = [TF.rotate(img, angle) for img in imgs]
                labels = [TF.rotate(img, angle) for img in labels]

            if self.with_random_crop and random.random() > 0.0:
                i, j, h, w = transforms.RandomResizedCrop(
                    size=self.img_size
                ).get_params(img=imgs[0], scale=(0.6, 1.0), ratio=(1.0, 1.0))

                imgs = [TF.resized_crop(img, i, j, h, w,
                                        size=(self.img_size, self.img_size),
                                        interpolation=Image.BICUBIC)
                        for img in imgs]
                labels = [TF.resized_crop(img, i, j, h, w,
                                        size=(self.img_size, self.img_size),
                                        interpolation=Image.NEAREST)
                        for img in labels]

            if self.with_scale_random_crop:
                scale_range = [1.0, 1.2]
                target_scale = scale_range[0] + random.random() * (scale_range[1] - scale_range[0])
                imgs = [pil_rescale(img, target_scale, order=3) for img in imgs]
                labels = [pil_rescale(img, target_scale, order=0) for img in labels]

                imgsize = imgs[0].size
                box = get_random_crop_box(imgsize=imgsize, cropsize=self.img_size)
                imgs = [pil_crop(img, box, cropsize=self.img_size, default_value=0)   for img in imgs]
                labels = [pil_crop(img, box, cropsize=self.img_size, default_value=255) for img in labels]

            if self.with_random_blur and random.random() > 0.0:
                radius = random.random()
                imgs = [img.filter(ImageFilter.GaussianBlur(radius=radius)) for img in imgs]

            if self.random_color_tf:
                cj = transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1)
                imgs = [cj(img) for img in imgs]

        if to_tensor:
            imgs, labels = to_tensor_and_norm(imgs, labels, mean=self.mean, std=self.std)

        return imgs, labels


def resize_shorter_then_center_crop(pil_img, size=256, interpolation=InterpolationMode.BICUBIC):
    img = transforms.Resize(size, interpolation=interpolation, antialias=True)(pil_img)
    img = transforms.CenterCrop(size)(img)
    return img
    

def to_tensor_and_norm(
    imgs: Sequence[Image.Image],
    labels: Sequence[Image.Image],
    mean: Optional[Sequence[float]] = None,
    std: Optional[Sequence[float]] = None,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:

    imgs_t: List[torch.Tensor] = [
        TF.normalize(TF.to_tensor(img.convert("RGB")),
                     mean=(mean if mean is not None else [0.5, 0.5, 0.5]),
                     std=(std if std is not None else [0.5, 0.5, 0.5]))
        for img in imgs
    ]
    labels_t: List[torch.Tensor] = [
        torch.from_numpy(np.array(lbl, dtype=np.uint8)).unsqueeze(0)
        for lbl in labels
    ]
    return imgs_t, labels_t


def pil_crop(image: Image.Image, 
             box: Tuple[int, ...],
             cropsize: int, 
             default_value: int) -> Image.Image:

    img = np.array(image)
    if img.ndim == 3:
        cont = np.ones((cropsize, cropsize, img.shape[2]), img.dtype) * default_value
    else:
        cont = np.ones((cropsize, cropsize), img.dtype) * default_value
    cont[box[0]:box[1], box[2]:box[3]] = img[box[4]:box[5], box[6]:box[7]]
    return Image.fromarray(cont)


def get_random_crop_box(
        imgsize: Tuple[int, int], 
        cropsize: int) -> Tuple[int, ...]:

    h, w = imgsize
    ch = min(cropsize, h)
    cw = min(cropsize, w)

    w_space = w - cropsize
    h_space = h - cropsize

    if w_space > 0:
        cont_left = 0
        img_left = random.randrange(w_space + 1)
    else:
        cont_left = random.randrange(-w_space + 1)
        img_left = 0

    if h_space > 0:
        cont_top = 0
        img_top = random.randrange(h_space + 1)
    else:
        cont_top = random.randrange(-h_space + 1)
        img_top = 0

    return cont_top, cont_top + ch, cont_left, cont_left + cw, img_top, img_top + ch, img_left, img_left + cw


def pil_rescale(img: Image.Image, scale: float, order: int) -> Image.Image:
    width, height = img.size  
    target_size = (int(np.round(width * scale)), int(np.round(height * scale)))
    return pil_resize(img, target_size, order)


def pil_resize(img: Image.Image, size: Tuple[int, int], order: int) -> Image.Image:
    if size[0] == img.size[0] and size[1] == img.size[1]:
        return img
    resample = Image.BICUBIC if order == 3 else Image.NEAREST
    return img.resize(size, resample)
