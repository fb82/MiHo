import numpy as np
import torch
import kornia as K
import kornia.feature as KF
import os, sys
from PIL import Image
import torchvision.transforms as tt
import src.sGLOH.DTM.src.dtm as dtm
import src.sGLOH.DTM.hz.hz as hz
import src.sGLOH.src.sgloh as sgloh
import torchvision.transforms as transforms


try:
    import pydegensac
    pydegensac_off = False
except:
    pydegensac_off = True
    import warnings
    warnings.warn("cannot load pydegensac - DegenSAC module will return no matches")

import cv2
import poselib
from lightglue import LightGlue as lg_lightglue, SuperPoint as lg_superpoint, DISK as lg_disk, SIFT as lg_sift, ALIKED as lg_aliked, DoGHardNet as lg_doghardnet
from lightglue.utils import load_image as lg_load_image, rbd as lg_rbd
from .ncc_dev import refinement_laf

from .lightglue_keypt2subpx import LightGlue as llg_lightglue, SuperPoint as llg_superpoint

# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
device = 'cpu'

# from kornia moons
def laf_from_opencv_kpts(kpts, mrSize=6.0, device=torch.device('cpu')):
    N = len(kpts)
    xy = torch.tensor([(x.pt[0], x.pt[1]) for x in kpts ], device=device, dtype=torch.float).view(1, N, 2)
    scales = torch.tensor([(mrSize * x.size) for x in kpts ], device=device, dtype=torch.float).view(1, N, 1, 1)
    angles = torch.tensor([(-x.angle) for x in kpts ], device=device, dtype=torch.float).view(1, N, 1)
    laf = K.feature.laf_from_center_scale_ori(xy, scales, angles).reshape(1, -1, 2, 3)
    return laf.reshape(1, -1, 2, 3)


class keynetaffnethardnet_module:
    def __init__(self, **args):
        self.upright = False
        self.th = 0.99
        self.num_features = 8000

        for k, v in args.items():
           setattr(self, k, v)

        with torch.inference_mode():
            self.detector = K.feature.KeyNetAffNetHardNet(num_features=self.num_features, upright=self.upright, device=device)


    def get_id(self):
        return ('keynetaffnethardnet_upright_' + str(self.upright) + '_th_' + str(self.th) + '_nfeat_' + str(self.num_features)).lower()


    def run(self, **args):
        with torch.inference_mode():
            kps1, _ , descs1 = self.detector(K.io.load_image(args['im1'], K.io.ImageLoadType.GRAY32, device=device).unsqueeze(0))
            kps2, _ , descs2 = self.detector(K.io.load_image(args['im2'], K.io.ImageLoadType.GRAY32, device=device).unsqueeze(0))
            val, idxs = K.feature.match_smnn(descs1.squeeze(), descs2.squeeze(), self.th)

        pt1 = None
        pt2 = None
        kps1 = kps1.squeeze().detach()[idxs[:, 0]].to(device)
        kps2 = kps2.squeeze().detach()[idxs[:, 1]].to(device)

        pt1, pt2, Hs_laf = refinement_laf(None, None, data1=kps1, data2=kps2, img_patches=False)

        return {'pt1': pt1, 'pt2': pt2, 'kp1': kps1, 'kp2': kps2, 'Hs': Hs_laf, 'val': val}


class pydegensac_module:
    def __init__(self, **args):
        self.px_th = 3
        self.conf = 0.9999
        self.max_iters = 100000
        self.mode = 'fundamental_matrix'

        for k, v in args.items():
           setattr(self, k, v)


    def get_id(self):
        return ('pydegensac_' + self.mode + '_th_' + str(self.px_th) + '_conf_' + str(self.conf) + '_max_iters_' + str(self.max_iters)).lower()

    if pydegensac_off:
        def run(self, **args):
            pt1 = args['pt1']
            pt2 = args['pt2']
            Hs = args['Hs']

            if torch.is_tensor(pt1):
                pt1 = np.ascontiguousarray(pt1.detach().cpu())
                pt2 = np.ascontiguousarray(pt2.detach().cpu())

            F = None
            mask = []

            pt1 = args['pt1'][mask]
            pt2 = args['pt2'][mask]
            Hs = args['Hs'][mask]

            return {'pt1': pt1, 'pt2': pt2, 'Hs': Hs, 'F': F, 'mask': mask}
    else:
        def run(self, **args):
            pt1 = args['pt1']
            pt2 = args['pt2']
            Hs = args['Hs']

            if torch.is_tensor(pt1):
                pt1 = np.ascontiguousarray(pt1.detach().cpu())
                pt2 = np.ascontiguousarray(pt2.detach().cpu())

            F = None
            mask = []

            if self.mode == 'fundamental_matrix':
                if (pt1.shape)[0] > 7:
                    F, mask = pydegensac.findFundamentalMatrix(pt1, pt2, px_th=self.px_th, conf=self.conf, max_iters=self.max_iters)

                pt1 = args['pt1'][mask]
                pt2 = args['pt2'][mask]
                Hs = args['Hs'][mask]
            else:
                if (pt1.shape)[0] > 3:
                    F, mask = pydegensac.findHomography(pt1, pt2, px_th=self.px_th, conf=self.conf, max_iters=self.max_iters)

                pt1 = args['pt1'][mask]
                pt2 = args['pt2'][mask]
                Hs = args['Hs'][mask]

            return {'pt1': pt1, 'pt2': pt2, 'Hs': Hs, 'F': F, 'mask': mask}


class magsac_module:
    def __init__(self, **args):
        self.px_th = 3
        self.conf = 0.9999
        self.max_iters = 100000
        self.mode = 'fundamental_matrix'

        for k, v in args.items():
           setattr(self, k, v)


    def get_id(self):
        return ('opencv_magsac_' + self.mode + '_th_' + str(self.px_th) + '_conf_' + str(self.conf) + '_max_iters_' + str(self.max_iters)).lower()


    def run(self, **args):
        pt1 = args['pt1']
        pt2 = args['pt2']
        Hs = args['Hs']

        if torch.is_tensor(pt1):
            pt1 = np.ascontiguousarray(pt1.detach().cpu())
            pt2 = np.ascontiguousarray(pt2.detach().cpu())

        F = None
        mask = []

        if self.mode == 'fundamental_matrix':
            if (pt1.shape)[0] > 7:
                try:
                    F, mask = cv2.findFundamentalMat(pt1, pt2, cv2.USAC_MAGSAC, self.px_th, self.conf, self.max_iters)
                except:
                    try:
                        idx = np.random.permutation(pt1.shape[0])
                        jdx = np.argsort(idx)
                        F, mask = cv2.findFundamentalMat(pt1[idx], pt2[idx], cv2.USAC_MAGSAC, self.px_th, self.conf, self.max_iters)
                        mask = mask[jdx]
                    except:
                        try:
                            F, mask = pydegensac.findFundamentalMatrix(pt1, pt2, px_th=self.px_th, conf=self.conf, max_iters=self.max_iters)
                        except:
                            pass

            if not isinstance(mask, np.ndarray):
                mask = []
            else:
                if len(mask.shape) > 1: mask = mask.squeeze(1) > 0

            pt1 = args['pt1'][mask]
            pt2 = args['pt2'][mask]
            Hs = args['Hs'][mask]
        else:
            if (pt1.shape)[0] > 3:
                try:
                    F, mask = cv2.findHomography(pt1, pt2, cv2.USAC_MAGSAC, self.px_th, self.conf, self.max_iters)
                except:
                    try:
                        idx = np.random.permutation(pt1.shape[0])
                        jdx = np.argsort(idx)
                        F, mask = cv2.findHomography(pt1[idx], pt2[idx], cv2.USAC_MAGSAC, self.px_th, self.conf, self.max_iters)
                        mask = mask[jdx]
                    except:
                        try:
                            F, mask = pydegensac.findHomography(pt1, pt2, px_th=self.px_th, conf=self.conf, max_iters=self.max_iters)
                        except:
                            pass

            if not isinstance(mask, np.ndarray):
                mask = []
            else:
                if len(mask.shape) > 1: mask = mask.squeeze(1) > 0

            pt1 = args['pt1'][mask]
            pt2 = args['pt2'][mask]
            Hs = args['Hs'][mask]

        return {'pt1': pt1, 'pt2': pt2, 'Hs': Hs, 'F': F, 'mask': mask}


class poselib_module:
    def __init__(self, **args):
        self.px_th = 3
        self.conf = 0.9999
        self.max_iters = 100000
        self.min_iters = 1000
        self.mode = 'fundamental_matrix'

        for k, v in args.items():
           setattr(self, k, v)


    def get_id(self):
        return ('poselib_' + self.mode + '_th_' + str(self.px_th) + '_conf_' + str(self.conf) + '_max_iters_' + str(self.max_iters) + '_min_iters_' + str(self.max_iters)).lower()


    def run(self, **args):
        pt1 = args['pt1']
        pt2 = args['pt2']
        Hs = args['Hs']

        if torch.is_tensor(pt1):
            pt1 = np.ascontiguousarray(pt1.detach().cpu())
            pt2 = np.ascontiguousarray(pt2.detach().cpu())

        F = None
        mask = []

        params = {
            'max_iterations' : self.max_iters,
            'min_iterations' : self.min_iters,
            'success_prob' : self.conf,
            'max_epipolar_error' : self.px_th
            }

        if self.mode == 'fundamental_matrix':
            if (pt1.shape)[0] > 7:

                F, info = poselib.estimate_fundamental(pt1, pt2, params, {})
                mask = info['inliers']

            pt1 = args['pt1'][mask]
            pt2 = args['pt2'][mask]
            Hs = args['Hs'][mask]
        else:
            if (pt1.shape)[0] > 3:
                F, info = poselib.estimate_homography(pt1, pt2, params, {})
                mask = info['inliers']

            pt1 = args['pt1'][mask]
            pt2 = args['pt2'][mask]
            Hs = args['Hs'][mask]

        return {'pt1': pt1, 'pt2': pt2, 'Hs': Hs, 'F': F, 'mask': mask}


class sift_blob_dtm_module:
    def __init__(self, **args):
        self.upright = False
        self.th = 0.99
        self.num_features = 8000
        self.rootsift = True
        self.use_blob_matching = True
        self.blob_args = {'pf': -10,  # f = 10 with union
                          'pn': 5,    # f' = 5
                          'ps': 16,   # to = 10
                          'use_stats': True,
                          'out_idx': 10,
                          'distance': 'L2',
                          'ss': 1024, # split size
                          'same_order': True,    
                          'device': device, # preferred to avoid OOM
                          'm': None, # matrix distance instead of desc1, desc2
                          }

        self.use_dtm = True
        self.dtm_only_spatial = False        
        self.dtm_args ={ 'st': [1., 0.],
                        'prepare_data': dtm.prepare_data_shaped,
                        'full_dtm': True,
                        }

        for k, v in args.items():
           setattr(self, k, v)

        with torch.inference_mode():
            self.detector = cv2.SIFT_create(self.num_features, contrastThreshold=-10000, edgeThreshold=10000)


    def get_id(self):
        use_dtm = '' if not self.use_dtm else 'dtm_'
        use_blob = '' if not self.use_blob_matching else 'blob_matching_'
        return ('sift_upright_' + str(self.upright) + '_rootsift_' + str(self.rootsift) + use_blob + use_dtm + '_th_' + str(self.th) + '_nfeat_' + str(self.num_features)).lower()


    def run(self, **args):

        im1 = cv2.imread(args['im1'], cv2.IMREAD_GRAYSCALE)
        kps1 = self.detector.detect(im1, None)

        if self.upright:
            idx = np.unique(np.asarray([[k.pt[0], k.pt[1]] for k in kps1]), axis=0, return_index=True)[1]
            kps1 = [kps1[ii] for ii in idx]
            for ii in range(len(kps1)):
                kps1[ii].angle = 0
        kps1, descs1 = self.detector.compute(im1, kps1)

        if self.rootsift:
            descs1 /= descs1.sum(axis=1, keepdims=True) + 1e-8
            descs1 = np.sqrt(descs1)

        im2 = cv2.imread(args['im2'], cv2.IMREAD_GRAYSCALE)
        kps2 = self.detector.detect(im2, None)

        if self.upright:
            idx = np.unique(np.asarray([[k.pt[0], k.pt[1]] for k in kps2]), axis=0, return_index=True)[1]
            kps2 = [kps2[ii] for ii in idx]
            for ii in range(len(kps2)):
                kps2[ii].angle = 0
        kps2, descs2 = self.detector.compute(im2, kps2)

        if self.rootsift:
            descs2 /= descs2.sum(axis=1, keepdims=True) + 1e-8
            descs2 = np.sqrt(descs2)

        pt1 = None
        pt2 = None
        kps1 = laf_from_opencv_kpts(kps1, device=device)
        kps2 = laf_from_opencv_kpts(kps2, device=device)
        
        kp1 = kps1[:, :, :, 2].to(torch.float).squeeze(0)
        kp2 = kps2[:, :, :, 2].to(torch.float).squeeze(0)
        
        if self.use_blob_matching:
            m_idx, m_val = dtm.blob_matching(kp1, kp2, torch.from_numpy(descs1).cuda(), torch.from_numpy(descs2).cuda(), **self.blob_args)
            m_idx = m_idx.to(device)
            m_val = m_val.to(device)
        else:
            with torch.inference_mode():
                m_val, m_idx = K.feature.match_smnn(torch.from_numpy(descs1).cuda(), torch.from_numpy(descs2).cuda(), self.th)
                m_val = m_val.squeeze().to(device)
                m_idx = m_idx.squeeze().to(device)

        if self.use_dtm:
            m_mask = torch.ones(m_val.shape[0], device=device, dtype=torch.bool)
            match_data = {
                'img': (args['im1'], args['im2']),
                'kp': [kp1,  kp2],
                'm_idx': m_idx,
                'm_val': m_val,
                'm_mask': m_mask,
            }
        
            if self.dtm_only_spatial: match_data['m_val'][:] = 1.0
        
            dtm_mask = dtm.dtm(match_data, show_in_progress=False, **self.dtm_args) <= 0
            m_idx = m_idx[dtm_mask]
            m_val = m_val[dtm_mask]
                
        kps1 = kps1.squeeze().detach()[m_idx[:, 0]].to(device)
        kps2 = kps2.squeeze().detach()[m_idx[:, 1]].to(device)

        pt1, pt2, Hs_laf = refinement_laf(None, None, data1=kps1, data2=kps2, img_patches=False)

        return {'pt1': pt1, 'pt2': pt2, 'kp1': kps1, 'kp2': kps2, 'Hs': Hs_laf, 'val': m_val}


class sift_module:
    def __init__(self, **args):
        self.upright = False
        self.th = 0.99
        self.num_features = 8000
        self.rootsift = True

        for k, v in args.items():
           setattr(self, k, v)

        with torch.inference_mode():
            self.detector = cv2.SIFT_create(self.num_features, contrastThreshold=-10000, edgeThreshold=10000)


    def get_id(self):
        return ('sift_upright_' + str(self.upright) + '_rootsift_' + str(self.rootsift) + '_th_' + str(self.th) + '_nfeat_' + str(self.num_features)).lower()


    def run(self, **args):

        im1 = cv2.imread(args['im1'], cv2.IMREAD_GRAYSCALE)
        kps1 = self.detector.detect(im1, None)

        if self.upright:
            idx = np.unique(np.asarray([[k.pt[0], k.pt[1]] for k in kps1]), axis=0, return_index=True)[1]
            kps1 = [kps1[ii] for ii in idx]
            for ii in range(len(kps1)):
                kps1[ii].angle = 0
        kps1, descs1 = self.detector.compute(im1, kps1)

        if self.rootsift:
            descs1 /= descs1.sum(axis=1, keepdims=True) + 1e-8
            descs1 = np.sqrt(descs1)

        im2 = cv2.imread(args['im2'], cv2.IMREAD_GRAYSCALE)
        kps2 = self.detector.detect(im2, None)

        if self.upright:
            idx = np.unique(np.asarray([[k.pt[0], k.pt[1]] for k in kps2]), axis=0, return_index=True)[1]
            kps2 = [kps2[ii] for ii in idx]
            for ii in range(len(kps2)):
                kps2[ii].angle = 0
        kps2, descs2 = self.detector.compute(im2, kps2)

        if self.rootsift:
            descs2 /= descs2.sum(axis=1, keepdims=True) + 1e-8
            descs2 = np.sqrt(descs2)

        with torch.inference_mode():
            val, idxs = K.feature.match_smnn(torch.from_numpy(descs1).cuda(), torch.from_numpy(descs2).cuda(), self.th)
            val = val.squeeze().to(device)
            idxs = idxs.squeeze().to(device)            

        pt1 = None
        pt2 = None
        kps1 = laf_from_opencv_kpts(kps1, device=device)
        kps2 = laf_from_opencv_kpts(kps2, device=device)

        kps1 = kps1.squeeze().detach()[idxs[:, 0]].to(device)
        kps2 = kps2.squeeze().detach()[idxs[:, 1]].to(device)

        pt1, pt2, Hs_laf = refinement_laf(None, None, data1=kps1, data2=kps2, img_patches=False)

        return {'pt1': pt1, 'pt2': pt2, 'kp1': kps1, 'kp2': kps2, 'Hs': Hs_laf, 'val': val}


# import matplotlib.pyplot as plt
class lightglue_module:
    def __init__(self, **args):
        self.upright = True
        self.num_features = 8000
        self.what = 'superpoint'
        self.resize = 1024 # this is default, set to None to disable
        self.aliked_model = "aliked-n16rot" # default is "aliked-n16"
        self.gray = False

        for k, v in args.items():
           setattr(self, k, v)

        with torch.inference_mode():
            if self.what == 'disk':
                self.extractor = lg_disk(max_num_keypoints=self.num_features).eval().to(device)
                self.matcher = lg_lightglue(features='disk').eval().to(device)
            elif self.what == 'aliked':
                self.extractor = lg_aliked(max_num_keypoints=self.num_features, model_name=self.aliked_model).eval().to(device)
                self.matcher = lg_lightglue(features='aliked').eval().to(device)
            elif self.what == 'sift':
                self.extractor = lg_sift(max_num_keypoints=self.num_features).eval().to(device)
                self.matcher = lg_lightglue(features='sift').eval().to(device)
            elif self.what == 'doghardnet':
                self.extractor = lg_doghardnet(max_num_keypoints=self.num_features).eval().to(device)
                self.matcher = lg_lightglue(features='doghardnet').eval().to(device)
            else:
                self.what = 'superpoint'
                self.extractor = lg_superpoint(max_num_keypoints=self.num_features).eval().to(device)
                self.matcher = lg_lightglue(features='superpoint').eval().to(device)


    def get_id(self):
        if self.what == 'aliked':
            plus_str = "_model_" + self.aliked_model
        else:
            plus_str = ''
            
        if self.gray:
            gray_str = '_gray'
        else:
            gray_str = ''
             
        return (self.what + gray_str + '_lightglue_upright_' + str(self.upright) + '_nfeat_' + str(self.num_features) + '_resize_' + str(self.resize) + plus_str).lower()


    def run(self, **args):
        if self.gray:
            args_ = {}
            for k in args.keys():
                args_[k] = args[k]

            gray = cv2.imread(args_['im1'], cv2.IMREAD_GRAYSCALE)
            im_g = cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
            cv2.imwrite('tmp1_gray.png', im_g)

            gray = cv2.imread(args_['im2'], cv2.IMREAD_GRAYSCALE)
            im_g = cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
            cv2.imwrite('tmp2_gray.png', im_g)

            args_['im1'] = 'tmp1_gray.png'
            args_['im2'] = 'tmp2_gray.png'
            
            args = args_

        # load each image as a torch.Tensor on GPU with shape (3,H,W), normalized in [0,1]
        img1 = lg_load_image(args['im1']).to(device)
        img2 = lg_load_image(args['im2']).to(device)

        # img2 = (img2.flip(1).permute(0, 2, 1).permute(1,2,0)[:, :, [2, 1, 0]] * 255).type(torch.uint8).detach().cpu().numpy()
        # cv2.imwrite('rot_test.png', img2)
        # img2 = lg_load_image('rot_test.png').to(device)

        with torch.inference_mode():
            feats1 = self.extractor.extract(img1, resize=self.resize)
            feats2 = self.extractor.extract(img2, resize=self.resize)
            matches12 = self.matcher({'image0': feats1, 'image1': feats2})
            feats1_, feats2_, matches12 = [lg_rbd(x) for x in [feats1, feats2, matches12]]
            idxs = matches12['matches']
            kps1 = feats1_['keypoints']
            kps2 = feats2_['keypoints']

        hw2 = torch.tensor(img2.shape[1:], device=device)

        if not self.upright:
            hw2_orig = hw2

            r_best = 0
            hw2_best = hw2
            kps2_best = kps2
            idxs_best = idxs

            for r in range(1, 4):
                img2 = img2.flip(1).permute(0, 2, 1)
                hw2 = torch.tensor(img2.shape[1:], device=device)

                with torch.inference_mode():
                    feats2 = self.extractor.extract(img2, resize=self.resize)
                    matches12 = self.matcher({'image0': feats1, 'image1': feats2})
                    feats1_, feats2_, matches12 = [lg_rbd(x) for x in [feats1, feats2, matches12]]
                    idxs = matches12['matches']
                    kps2 = feats2_['keypoints']

                if idxs.shape[0] > idxs_best.shape[0]:
                    idxs_best = idxs
                    r_best = r
                    hw2_best = hw2
                    kps2_best = kps2

            a = -r_best / 2.0 * np.pi
            R = torch.tensor([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], device=device)
            kps2 = ((R @ (kps2_best.permute(1, 0) - (torch.tensor([[hw2_best[1]], [hw2_best[0]]], device=device) / 2) ).type(torch.double)) + (torch.tensor([[hw2_orig[1]], [hw2_orig[0]]], device=device) / 2).type(torch.double)).permute(1, 0)
            idxs = idxs_best

            # plt.figure()
            # plt.axis('off')
            # img = cv2.imread('rot_test.png', cv2.IMREAD_GRAYSCALE)
            # plt.imshow(img)
            # plt.plot(kps2[:, 0].detach().cpu().numpy(), kps2[:, 1].detach().cpu().numpy(), linestyle='', color='red', marker='.')

        pt1 = kps1.squeeze().detach()[idxs[:, 0]].to(device)
        pt2 = kps2.squeeze().detach()[idxs[:, 1]].to(device)

        pt1, pt2, Hs_laf = refinement_laf(None, None, pt1=pt1, pt2=pt2, img_patches=False) # No refinement LAF!!!

        if self.gray:
            os.remove('tmp1_gray.png')
            os.remove('tmp2_gray.png')
        
        return {'pt1': pt1, 'pt2': pt2, 'Hs': Hs_laf}


# import matplotlib.pyplot as plt
class loftr_module:
    def __init__(self, **args):
        self.outdoor = True
        self.upright = True
        self.resize = None
        self.prev_outdoor = None
        # self.resize = [800, 600]

        for k, v in args.items():
           setattr(self, k, v)

        if self.outdoor == True:
            pretrained = 'outdoor'
            self.prev_outdoor = True
        else:
            pretrained = 'indoor_new'
            self.prev_outdoor = False

        with torch.inference_mode():
            self.matcher = KF.LoFTR(pretrained=pretrained).to(device).eval()


    def get_id(self):
        return ('loftr_outdoor_' + str(self.outdoor) + '_upright_' + str(self.upright)).lower()


    def run(self, **args):
        if self.prev_outdoor != self.outdoor:
            if self.outdoor == True:
                pretrained = 'outdoor'
                self.prev_outdoor = True
            else:
                pretrained = 'indoor_new'
                self.prev_outdoor = False

            with torch.inference_mode():
                self.matcher = KF.LoFTR(pretrained=pretrained).to(device).eval()

        image0 = K.io.load_image(args['im1'], K.io.ImageLoadType.GRAY32, device=device)
        image1 = K.io.load_image(args['im2'], K.io.ImageLoadType.GRAY32, device=device)

        # image1 = (image1 * 255).flip(1).permute(0, 2, 1).squeeze().type(torch.uint8).detach().cpu().numpy()
        # cv2.imwrite('rot_test.png', image1)
        # image1 = K.io.load_image('rot_test.png', K.io.ImageLoadType.GRAY32, device=device)

        hw1 = image0.shape[1:]
        hw2 = image1.shape[1:]

        if not (self.resize is None):
            ms = min(self.resize)
            Ms = max(self.resize)

            if hw1[0] > hw1[1]:
                sz = [Ms, ms]
                ratio_ori = float(hw1[0]) / hw1[1]
            else:
                sz = [ms, Ms]
                ratio_ori = float(hw1[1]) / hw1[0]

            ratio_new = float(Ms) / ms
            if np.abs(ratio_ori - ratio_new) > np.abs(1 - ratio_new):
                sz = [ms, ms]

            K.geometry.resize(image0, (sz[0], sz[1]), antialias=True)

            if hw2[0] > hw2[1]:
                sz = [Ms, ms]
                ratio_ori = float(hw2[0]) / hw2[1]
            else:
                sz = [ms, Ms]
                ratio_ori = float(hw2[1]) / hw2[0]

            ratio_new = float(Ms) / ms
            if np.abs(ratio_ori - ratio_new) > np.abs(1 - ratio_new):
                sz = [ms, ms]

            K.geometry.resize(image1, (sz[0], sz[1]), antialias=True)

        hw1_ = image0.shape[1:]
        hw2_ = image1.shape[1:]

        input_dict = {
            "image0": image0.unsqueeze(0),  # LofTR works on grayscale images only
            "image1": image1.unsqueeze(0),
        }

        with torch.inference_mode():
            correspondences = self.matcher(input_dict)

        kps1 = correspondences["keypoints0"]
        kps2 = correspondences["keypoints1"]

        if not self.upright:
            hw2_orig = hw2_

            r_best = 0
            hw2_best = hw2_
            kps1_best = kps1
            kps2_best = kps2

            for r in range(1, 4):
                image1 = image1.flip(1).permute(0, 2, 1)
                hw2__ = torch.tensor(image1.shape[1:], device=device)

                input_dict = {
                    "image0": image0.unsqueeze(0),  # LofTR works on grayscale images only
                    "image1": image1.unsqueeze(0),
                }

                with torch.inference_mode():
                    correspondences = self.matcher(input_dict)

                kps1 = correspondences["keypoints0"]
                kps2 = correspondences["keypoints1"]

                if kps1.shape[0] > kps1_best.shape[0]:
                    r_best = r
                    hw2_best = hw2__
                    kps1_best = kps1
                    kps2_best = kps2

            a = -r_best / 2.0 * np.pi
            R = torch.tensor([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], device=device)
            kps1 = kps1_best
            kps2 = ((R @ (kps2_best.permute(1, 0) - (torch.tensor([[hw2_best[1]], [hw2_best[0]]], device=device) / 2) ).type(torch.double)) + (torch.tensor([[hw2_orig[1]], [hw2_orig[0]]], device=device) / 2).type(torch.double)).permute(1, 0)

        kps1 = kps1.detach().to(device).clone()
        kps2 = kps2.detach().to(device).clone()

        kps1[:, 0] = kps1[:, 0] * (hw1[1] / float(hw1_[1]))
        kps1[:, 1] = kps1[:, 1] * (hw1[0] / float(hw1_[0]))

        kps2[:, 0] = kps2[:, 0] * (hw2[1] / float(hw2_[1]))
        kps2[:, 1] = kps2[:, 1] * (hw2[0] / float(hw2_[0]))

        # plt.figure()
        # plt.axis('off')
        # img = cv2.imread('rot_test.png', cv2.IMREAD_GRAYSCALE)
        # plt.imshow(img)
        # plt.plot(kps2[:, 0].detach().cpu().numpy(), kps2[:, 1].detach().cpu().numpy(), linestyle='', color='red', marker='.')

        pt1, pt2, Hs_laf = refinement_laf(None, None, pt1=kps1, pt2=kps2, img_patches=False)
        # pt1, pt2, Hs_laf = refinement_laf(None, None, pt1=kps1, pt2=kps2, img_patches=False) # No refinement LAF!!!

        return {'pt1': pt1, 'pt2': pt2, 'Hs': Hs_laf}


class keypt2subpx_module:
    def __init__(self, **args):
        self.upright = True
        self.num_features = 8000
        self.what = 'superpoint'
        self.resize = 1024 # this is default, set to None to disable
        self.keypt2subpx = torch.hub.load('KimSinjeong/keypt2subpx', 'Keypt2Subpx', pretrained=True, detector='splg').to(device)
        self.gray = False

        for k, v in args.items():
           setattr(self, k, v)

        with torch.inference_mode():
            self.extractor = llg_superpoint(max_num_keypoints=self.num_features).eval().to(device)
            self.matcher = llg_lightglue(features='superpoint').eval().to(device)

    def get_id(self):
        if self.gray:
            gray_str = '_gray'
        else:
            gray_str = ''

        return (self.what + gray_str + '_lightglue_keypt2subpx_upright_' + str(self.upright) + '_nfeat_' + str(self.num_features) + '_resize_' + str(self.resize)).lower()


    def run(self, **args):
        if self.gray:
            args_ = {}
            for k in args.keys():
                args_[k] = args[k]

            gray = cv2.imread(args_['im1'], cv2.IMREAD_GRAYSCALE)
            im_g = cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
            cv2.imwrite('tmp1_gray.png', im_g)

            gray = cv2.imread(args_['im2'], cv2.IMREAD_GRAYSCALE)
            im_g = cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
            cv2.imwrite('tmp2_gray.png', im_g)

            args_['im1'] = 'tmp1_gray.png'
            args_['im2'] = 'tmp2_gray.png'
            
            args = args_

        # load each image as a torch.Tensor on GPU with shape (3,H,W), normalized in [0,1]
        img1 = lg_load_image(args['im1']).to(device)
        img2 = lg_load_image(args['im2']).to(device)

        # img2 = (img2.flip(1).permute(0, 2, 1).permute(1,2,0)[:, :, [2, 1, 0]] * 255).type(torch.uint8).detach().cpu().numpy()
        # cv2.imwrite('rot_test.png', img2)
        # img2 = lg_load_image('rot_test.png').to(device)

        with torch.inference_mode():
            feats1 = self.extractor.extract(img1, resize=self.resize)
            feats2 = self.extractor.extract(img2, resize=self.resize)
            matches12 = self.matcher({'image0': feats1, 'image1': feats2})
            feats1_, feats2_, matches12 = [lg_rbd(x) for x in [feats1, feats2, matches12]]
            idxs = matches12['matches']
            kps1 = feats1_['keypoints'][idxs[:,0]]
            kps2 = feats2_['keypoints'][idxs[:,1]]
            desc1 = feats1_['descriptors'][idxs[:,0]]
            desc2 = feats2_['descriptors'][idxs[:,1]]
            score1 = feats1_['score_map'].unsqueeze(0)
            score2 = feats2_['score_map'].unsqueeze(0)
            img1_ = feats1_['image']
            img2_ = feats2_['image']

            if kps1.shape[0] == 0:
                rkps1 = kps1
                rkps2 = kps2
            else:
                rkps1, rkps2 = self.keypt2subpx(kps1, kps2, img1_, img2_, desc1, desc2, score1, score2)
                rkps1 = (rkps1 + 0.5) / feats1_['scales'] - 0.5
                rkps2 = (rkps2 + 0.5) / feats2_['scales'] - 0.5

        # feats["keypoints"] = (feats["keypoints"] + 0.5) / scales[None] - 0.5


        hw2 = torch.tensor(img2.shape[1:], device=device)

        if not self.upright:
            hw2_orig = hw2

            r_best = 0
            hw2_best = hw2
            rkps1_best = rkps1
            rkps2_best = rkps2
            idxs_best = idxs

            for r in range(1, 4):
                img2 = img2.flip(1).permute(0, 2, 1)
                hw2 = torch.tensor(img2.shape[1:], device=device)

                with torch.inference_mode():
                    feats2 = self.extractor.extract(img2, resize=self.resize)
                    matches12 = self.matcher({'image0': feats1, 'image1': feats2})
                    feats1_, feats2_, matches12 = [lg_rbd(x) for x in [feats1, feats2, matches12]]
                    idxs = matches12['matches']
                    kps1 = feats1_['keypoints'][idxs[:,0]]
                    kps2 = feats2_['keypoints'][idxs[:,1]]
                    desc1 = feats1_['descriptors'][idxs[:,0]]
                    desc2 = feats2_['descriptors'][idxs[:,1]]
                    score1 = feats1_['score_map'].unsqueeze(0)
                    score2 = feats2_['score_map'].unsqueeze(0)
                    img1_ = feats1_['image']
                    img2_ = feats2_['image']

                    if kps1.shape[0] == 0:
                        rkps1 = kps1
                        rkps2 = kps2
                    else:
                        rkps1, rkps2 = self.keypt2subpx(kps1, kps2, img1_, img2_, desc1, desc2, score1, score2)
                        rkps1 = (rkps1 + 0.5) / feats1_['scales'] - 0.5
                        rkps2 = (rkps2 + 0.5) / feats2_['scales'] - 0.5

                if idxs.shape[0] > idxs_best.shape[0]:
                    idxs_best = idxs
                    r_best = r
                    hw2_best = hw2

                    rkps1_best = rkps1
                    rkps2_best = rkps2

            if not self.upright:
                rkps1 = rkps1_best

            a = -r_best / 2.0 * np.pi
            R = torch.tensor([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], device=device)
            rkps2 = ((R @ (rkps2_best.permute(1, 0) - (torch.tensor([[hw2_best[1]], [hw2_best[0]]], device=device) / 2) ).type(torch.double)) + (torch.tensor([[hw2_orig[1]], [hw2_orig[0]]], device=device) / 2).type(torch.double)).permute(1, 0)
            idxs = idxs_best

            # plt.figure()
            # plt.axis('off')
            # img = cv2.imread('rot_test.png', cv2.IMREAD_GRAYSCALE)
            # plt.imshow(img)
            # plt.plot(kps2[:, 0].detach().cpu().numpy(), kps2[:, 1].detach().cpu().numpy(), linestyle='', color='red', marker='.')

        pt1 = rkps1.squeeze().detach()
        pt2 = rkps2.squeeze().detach()

        pt1, pt2, Hs_laf = refinement_laf(None, None, pt1=pt1, pt2=pt2, img_patches=False) # No refinement LAF!!!

        if self.gray:
            os.remove('tmp1_gray.png')
            os.remove('tmp2_gray.png')

        return {'pt1': pt1, 'pt2': pt2, 'Hs': Hs_laf}


conf_path = os.path.split(__file__)[0]
sys.path.append(os.path.join(conf_path, 'mast3r'))

from mast3r.model import AsymmetricMASt3R
from mast3r.fast_nn import fast_reciprocal_NNs

from dust3r.inference import inference as mast3r_inference
from dust3r.utils.image import load_images as mast3r_load_images

class mast3r_module:
    def __init__(self, **args):
        self.upright = True
        self.model_name = 'naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric'
        self.max_matches = 2048
        self.resize = 512
        self.gray = False

        for k, v in args.items():
           setattr(self, k, v)

        # you can put the path to a local checkpoint in model_name if needed
        self.model = AsymmetricMASt3R.from_pretrained(self.model_name).to(device)


    def get_id(self):
        mast3r_name = 'mast3r_gray' if self.gray else 'mast3r'
        
        return (mast3r_name + '_upright_' + str(self.upright) + '_max_matches_' + str(self.max_matches) + '_resize_' + str(self.resize)).lower()


    def run(self, **args):
        warnings.simplefilter(action='ignore', category=FutureWarning)

        if self.gray:
            args_ = {}
            for k in args.keys():
                args_[k] = args[k]

            gray = cv2.imread(args_['im1'], cv2.IMREAD_GRAYSCALE)
            im_g = cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
            cv2.imwrite('tmp1_gray.png', im_g)

            gray = cv2.imread(args_['im2'], cv2.IMREAD_GRAYSCALE)
            im_g = cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
            cv2.imwrite('tmp2_gray.png', im_g)

            args_['im1'] = 'tmp1_gray.png'
            args_['im2'] = 'tmp2_gray.png'
            
            args = args_

        image0 = args['im1']
        image1 = args['im2']

        im1 = K.io.load_image(args['im2'], K.io.ImageLoadType.GRAY32, device=device)
        hw1 = im1.shape[1:]

        images = mast3r_load_images([image0, image1], size=self.resize, verbose=False)
        output = mast3r_inference([tuple(images)], self.model, device, batch_size=1, verbose=False)

        # at this stage, you have the raw dust3r predictions
        view1, pred1 = output['view1'], output['pred1']
        view2, pred2 = output['view2'], output['pred2']

        desc1, desc2 = pred1['desc'].squeeze(0).detach(), pred2['desc'].squeeze(0).detach()

        # find 2D-2D matches between the two images
        matches_im0, matches_im1 = fast_reciprocal_NNs(desc1, desc2, subsample_or_initxy1=8,
                                                       device=device, dist='dot', block_size=2**13)

        # ignore small border around the edge
        H0, W0 = view1['true_shape'][0]
        valid_matches_im0 = (matches_im0[:, 0] >= 3) & (matches_im0[:, 0] < int(W0) - 3) & (
            matches_im0[:, 1] >= 3) & (matches_im0[:, 1] < int(H0) - 3)

        H1, W1 = view2['true_shape'][0]
        valid_matches_im1 = (matches_im1[:, 0] >= 3) & (matches_im1[:, 0] < int(W1) - 3) & (
            matches_im1[:, 1] >= 3) & (matches_im1[:, 1] < int(H1) - 3)

        valid_matches = valid_matches_im0 & valid_matches_im1
        matches_im0, matches_im1 = matches_im0[valid_matches], matches_im1[valid_matches]

        kps1 = matches_im0
        kps2 = matches_im1

        rot_val = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]

        if not self.upright:
            r_best = 0

            hw1_best = hw1
            hw1_orig = hw1

            kps1_best = kps1
            kps2_best = kps2

            for r in range(1, 4):
                aux_im = cv2.imread(image1)
                aux_im = cv2.rotate(aux_im, rot_val[r])
                cv2.imwrite('aux_rot.png', aux_im)

                im1 = K.io.load_image('aux_rot.png', K.io.ImageLoadType.GRAY32, device=device)
                hw1 = im1.shape[1:]

                images = mast3r_load_images([image0, 'aux_rot.png'], size=self.resize, verbose=False)
                output = mast3r_inference([tuple(images)], self.model, device, batch_size=1, verbose=False)

                # at this stage, you have the raw dust3r predictions
                view1, pred1 = output['view1'], output['pred1']
                view2, pred2 = output['view2'], output['pred2']

                desc1, desc2 = pred1['desc'].squeeze(0).detach(), pred2['desc'].squeeze(0).detach()

                # find 2D-2D matches between the two images
                matches_im0, matches_im1 = fast_reciprocal_NNs(desc1, desc2, subsample_or_initxy1=8,
                                                               device=device, dist='dot', block_size=2**13)

                # ignore small border around the edge
                H0, W0 = view1['true_shape'][0]
                valid_matches_im0 = (matches_im0[:, 0] >= 3) & (matches_im0[:, 0] < int(W0) - 3) & (
                    matches_im0[:, 1] >= 3) & (matches_im0[:, 1] < int(H0) - 3)

                H1, W1 = view2['true_shape'][0]
                valid_matches_im1 = (matches_im1[:, 0] >= 3) & (matches_im1[:, 0] < int(W1) - 3) & (
                    matches_im1[:, 1] >= 3) & (matches_im1[:, 1] < int(H1) - 3)

                valid_matches = valid_matches_im0 & valid_matches_im1
                matches_im0, matches_im1 = matches_im0[valid_matches], matches_im1[valid_matches]

                kps1 = matches_im0
                kps2 = matches_im1

                if kps1.shape[0] > kps1_best.shape[0]:
                    r_best = r
                    hw1_best = hw1
                    kps1_best = kps1
                    kps2_best = kps2
                    
                os.remove('aux_rot.png')
                    
            a = -r_best / 2.0 * np.pi
            R = torch.tensor([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], device=device)

            kps1 = kps1_best
            kps2 = ((R @ (kps2_best.permute(1, 0) - (torch.tensor([[hw1_best[1]], [hw1_best[0]]], device=device) / 2) ).type(torch.double)) + (torch.tensor([[hw1_orig[1]], [hw1_orig[0]]], device=device) / 2).type(torch.double)).permute(1, 0)

        # # visualize a few matches
        # from matplotlib import pyplot as pl

        # n_viz = 10
        # num_matches = matches_im0.shape[0]
        # match_idx_to_viz = np.round(np.linspace(0, num_matches - 1, n_viz)).astype(int)
        # viz_matches_im0, viz_matches_im1 = matches_im0[match_idx_to_viz], matches_im1[match_idx_to_viz]

        # image_mean = torch.as_tensor([0.5, 0.5, 0.5], device='cpu').reshape(1, 3, 1, 1)
        # image_std = torch.as_tensor([0.5, 0.5, 0.5], device='cpu').reshape(1, 3, 1, 1)

        # viz_imgs = []
        # for i, view in enumerate([view1, view2]):
            # rgb_tensor = view['img'] * image_std + image_mean
            # viz_imgs.append(rgb_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy())

        # H0, W0, H1, W1 = *viz_imgs[0].shape[:2], *viz_imgs[1].shape[:2]
        # img0 = np.pad(viz_imgs[0], ((0, max(H1 - H0, 0)), (0, 0), (0, 0)), 'constant', constant_values=0)
        # img1 = np.pad(viz_imgs[1], ((0, max(H0 - H1, 0)), (0, 0), (0, 0)), 'constant', constant_values=0)
        # img = np.concatenate((img0, img1), axis=1)
        # pl.figure()
        # pl.imshow(img)
        # cmap = pl.get_cmap('jet')
        # for i in range(n_viz):
            # (x0, y0), (x1, y1) = viz_matches_im0[i].T, viz_matches_im1[i].T
            # pl.plot([x0, x1 + W0], [y0, y1], '-+', color=cmap(i / (n_viz - 1)), scalex=False, scaley=False)
        # pl.show(block=True)

        max_m = self.max_matches
        n_m = kps1.shape[0]
        if np.isfinite(max_m) and (n_m > max_m):
            idx = np.linspace(0, n_m - 1, max_m).astype(int)
            kps1 = kps1[idx]
            kps2 = kps2[idx]

        s1 = max(Image.open(image0).size)
        s2 = max(Image.open(image1).size)

        kps1 = torch.tensor(kps1 * s1 / self.resize, device=device, dtype=torch.float)
        kps2 = torch.tensor(kps2 * s2 / self.resize, device=device, dtype=torch.float)

        pt1 = kps1.squeeze().detach()
        pt2 = kps2.squeeze().detach()

        pt1, pt2, Hs_laf = refinement_laf(None, None, pt1=kps1, pt2=kps2, img_patches=False)
        # pt1, pt2, Hs_laf = refinement_laf(None, None, pt1=kps1, pt2=kps2, img_patches=False) # No refinement LAF!!!

        if self.gray:
            os.remove('tmp1_gray.png')
            os.remove('tmp2_gray.png')

        return {'pt1': pt1, 'pt2': pt2, 'Hs': Hs_laf}


from romatch import roma_outdoor, roma_indoor, tiny_roma_v1_outdoor

class roma_module:
    def __init__(self, **args):
        self.upright = True
        self.use_tiny = False
        self.coarse_resolution = 560
        self.upsample_resolution = 864
        self.max_keypoints = 2048
        self.outdoor = True
        self.prev_outdoor = None
        self.gray = False

        for k, v in args.items():
           setattr(self, k, v)

        roma_args = {}
        if not (self.coarse_resolution is None):
            roma_args['coarse_res'] = self.coarse_resolution
        if not (self.upsample_resolution is None):
            roma_args['upsample_res'] = self.upsample_resolution

        if self.use_tiny:
            self.roma_model = tiny_roma_v1_outdoor(device=device)
        else:
            if self.outdoor == True:
                self.roma_model = roma_outdoor(device=device, **roma_args)
                self.prev_outdoor = True
            else:
                self.roma_model = roma_indoor(device=device, **roma_args)
                self.prev_outdoor = True


    def get_id(self):
         roma_name = 'roma_gray' if self.gray else 'roma' 
         
         return (roma_name + '_outdoor_' + str(self.outdoor) + '_upright_' + str(self.upright) + '_use_tiny_' + str(self.use_tiny) + '_max_keypoints_' + str(self.max_keypoints) + '_cu_res_' + str(self.coarse_resolution) + '_' + str(self.upsample_resolution)).lower()


    def run(self, **args):
        if self.gray:
            args_ = {}
            for k in args.keys():
                args_[k] = args[k]

            gray = cv2.imread(args_['im1'], cv2.IMREAD_GRAYSCALE)
            im_g = cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
            cv2.imwrite('tmp1_gray.png', im_g)

            gray = cv2.imread(args_['im2'], cv2.IMREAD_GRAYSCALE)
            im_g = cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
            cv2.imwrite('tmp2_gray.png', im_g)

            args_['im1'] = 'tmp1_gray.png'
            args_['im2'] = 'tmp2_gray.png'
            
            args = args_

        if (self.outdoor != self.prev_outdoor) and not self.use_tiny:
            roma_args = {}
            if not (self.coarse_resolution is None):
                roma_args['coarse_res'] = self.coarse_resolution
            if not (self.upsample_resolution is None):
                roma_args['upsample_res'] = self.upsample_resolution

            if self.outdoor == True:
                self.roma_model = roma_outdoor(device=device, **roma_args)
                self.prev_outdoor = True
            else:
                self.roma_model = roma_indoor(device=device, **roma_args)
                self.prev_outdoor = False

        H, W = self.roma_model.get_output_resolution()

        im1 = Image.open(args['im1'])
        im1 = im1.convert("RGB")

        im2 = Image.open(args['im2'])
        im2 = im2.convert("RGB")

        W_A, H_A = im1.size
        W_B, H_B = im2.size

        im1 = im1.resize((W, H))
        im2 = im2.resize((W, H))

        # Match
        if self.use_tiny:
            warp, certainty = self.roma_model.match(im1, im2)
        else:
            warp, certainty = self.roma_model.match(im1, im2)

        # Sample matches for estimation
        sampling_args = {}
        if not (self.max_keypoints is None):
            sampling_args['num'] = self.max_keypoints

        matches, certainty = self.roma_model.sample(warp, certainty, **sampling_args)
        kps1, kps2 = self.roma_model.to_pixel_coordinates(matches, H, W, H, W)

        rot_val = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]

        if not self.upright:
            r_best = 0

            hw1_best = [H_B, W_B]
            hw1_orig = [H_B, W_B]

            kps1_best = kps1
            kps2_best = kps2

            for r in range(1, 4):
                aux_im = cv2.imread(args['im2'])
                aux_im = cv2.rotate(aux_im, rot_val[r])
                cv2.imwrite('aux_rot.png', aux_im)

                im2 = Image.open('aux_rot.png')
                im2 = im2.convert("RGB")
        
                W_B, H_B = im2.size        
                im2 = im2.resize((W, H))
                hw1 = [H_B, W_B]

                if self.use_tiny:
                    warp, certainty = self.roma_model.match(im1, im2)
                else:
                    warp, certainty = self.roma_model.match(im1, im2)

                # Sample matches for estimation
                sampling_args = {}
                if not (self.max_keypoints is None):
                    sampling_args['num'] = self.max_keypoints

                matches, certainty = self.roma_model.sample(warp, certainty, **sampling_args)
                kps1, kps2 = self.roma_model.to_pixel_coordinates(matches, H, W, H, W)

                if kps1.shape[0] > kps1_best.shape[0]:
                    r_best = r
                    hw1_best = hw1
                    kps1_best = kps1
                    kps2_best = kps2
                    
                os.remove('aux_rot.png')

            a = -r_best / 2.0 * np.pi
            R = torch.tensor([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], device=device)

            kps1 = kps1_best
            kps2 = ((R @ (kps2_best.permute(1, 0) - (torch.tensor([[hw1_best[1]], [hw1_best[0]]], device=device) / 2) ).type(torch.double)) + (torch.tensor([[hw1_orig[1]], [hw1_orig[0]]], device=device) / 2).type(torch.double)).permute(1, 0)

        kps1 = kps1.detach().to(device)
        kps2 = kps2.detach().to(device)

        kps1 = kps1 / torch.tensor([W/float(W_A), H/float(H_A)], device=device).unsqueeze(0)
        kps2 = kps2 / torch.tensor([W/float(W_B), H/float(H_B)], device=device).unsqueeze(0)

        pt1, pt2, Hs_laf = refinement_laf(None, None, pt1=kps1, pt2=kps2, img_patches=False)
        # pt1, pt2, Hs_laf = refinement_laf(None, None, pt1=kps1, pt2=kps2, img_patches=False) # No refinement LAF!!!

        if self.gray:
            os.remove('tmp1_gray.png')
            os.remove('tmp2_gray.png')

        return {'pt1': pt1, 'pt2': pt2, 'Hs': Hs_laf}


class sift_hardnet_module:
    def __init__(self, **args):
        self.upright = False
        self.affine = False
        self.th = 0.99
        self.num_features = 8000
        self.scale_laf = 1.0

        for k, v in args.items():
           setattr(self, k, v)

        with torch.inference_mode():
            self.detector = cv2.SIFT_create(self.num_features, contrastThreshold=-10000, edgeThreshold=10000)

            desc = K.feature.HardNet(pretrained=True).to(device)
            self.desc = K.feature.LAFDescriptor(patch_descriptor_module=desc)

            if not self.upright:
                self.ori_module = K.feature.LAFOrienter(angle_detector=K.feature.OriNet(pretrained=True).to(device))
            else:
                self.ori_module = K.feature.PassLAF()

            if self.affine:
                self.aff_module =  K.feature.LAFAffNetShapeEstimator(pretrained=True).to(device)
            else:
                self.aff_module = K.feature.PassLAF()


    def get_id(self):
        return ('sift_hardnet_upright_' + str(self.upright) + '_th_' + str(self.th) + '_nfeat_' + str(self.num_features) + '_scale_' + str(self.scale_laf) + '_affine_' + str(self.affine)).lower()


    def run(self, **args):
        im1 = cv2.imread(args['im1'], cv2.IMREAD_GRAYSCALE)
        kps1 = self.detector.detect(im1, None)

        idx = np.unique(np.asarray([[k.pt[0], k.pt[1]] for k in kps1]), axis=0, return_index=True)[1]
        kps1 = [kps1[ii] for ii in idx]
        for ii in range(len(kps1)):
            kps1[ii].angle = 0
                
        with torch.inference_mode():
            im1 = K.io.load_image(args['im1'], K.io.ImageLoadType.GRAY32, device=device).unsqueeze(0)
                   
            kp1 = laf_from_opencv_kpts(kps1, device=device)
            kp1 = KF.scale_laf(kp1, self.scale_laf)            
            laf1 = self.aff_module(kp1, im1)
            kps1 = self.ori_module(laf1, im1)
    
            desc1 = self.desc(im1, kps1).squeeze(0)

        im2 = cv2.imread(args['im2'], cv2.IMREAD_GRAYSCALE)
        kps2 = self.detector.detect(im2, None)

        idx = np.unique(np.asarray([[k.pt[0], k.pt[1]] for k in kps2]), axis=0, return_index=True)[1]
        kps2 = [kps2[ii] for ii in idx]
        for ii in range(len(kps2)):
            kps2[ii].angle = 0
                
        with torch.inference_mode():
            im2 = K.io.load_image(args['im2'], K.io.ImageLoadType.GRAY32, device=device).unsqueeze(0)
                   
            kp2 = laf_from_opencv_kpts(kps2, device=device)
            kp2 = KF.scale_laf(kp2, self.scale_laf)            
            laf2 = self.aff_module(kp2, im2)
            kps2 = self.ori_module(laf2, im2)
    
            desc2 = self.desc(im2, kps2).squeeze(0)

        with torch.inference_mode():
            val, idxs = K.feature.match_smnn(desc1, desc2, self.th)

        pt1 = None
        pt2 = None

        kps1 = kps1.squeeze().detach()[idxs[:, 0]].to(device)
        kps2 = kps2.squeeze().detach()[idxs[:, 1]].to(device)

        pt1, pt2, Hs_laf = refinement_laf(None, None, data1=kps1, data2=kps2, img_patches=False)

        return {'pt1': pt1, 'pt2': pt2, 'kp1': kps1, 'kp2': kps2, 'Hs': Hs_laf, 'val': val}


def load_to_tensor(image_path, grayscale=False):
    image = Image.open(image_path)

    what = [tt.PILToTensor()]
    if grayscale: what.append(tt.Grayscale())    
    transform = tt.Compose(what)

    return transform(image).to(device)


class hz_plus_hardnet_module:
    def __init__(self, **args):
        self.upright = False
        self.affine = False
        self.th = 0.99
        self.max_pts = 8000
        self.block_memory = 16*10**6 
        self.scale_laf = 1.0

        for k, v in args.items():
           setattr(self, k, v)

        with torch.inference_mode():
            desc = K.feature.HardNet(pretrained=True).to(device)
            self.desc = K.feature.LAFDescriptor(patch_descriptor_module=desc)

            if not self.upright:
                self.ori_module = K.feature.LAFOrienter(angle_detector=K.feature.OriNet(pretrained=True).to(device))
            else:
                self.ori_module = K.feature.PassLAF()

            if self.affine:
                self.aff_module =  K.feature.LAFAffNetShapeEstimator(pretrained=True).to(device)
            else:
                self.aff_module = K.feature.PassLAF()


    def get_id(self):
        return ('hz_plus_hardnet_upright_' + str(self.upright) + '_th_' + str(self.th) + '_nfeat_' + str(self.max_pts)  + '_scale_' + str(self.scale_laf) + '_affine_' + str(self.affine)).lower()


    def run(self, **args):

        with torch.inference_mode():
            im1 = load_to_tensor(args['im1']).to(torch.float)
            kpts, responses = hz.hz_plus(im1, output_format='laf', block_mem=self.block_memory, max_max_pts=self.max_pts)
            kp1 = KF.ellipse_to_laf(kpts[None]).to(torch.float)
            kp1 = KF.scale_laf(kp1, self.scale_laf)
   
        with torch.inference_mode():
            im1 = K.io.load_image(args['im1'], K.io.ImageLoadType.GRAY32, device=device).unsqueeze(0)
                   
            laf1 = self.aff_module(kp1, im1)
            kps1 = self.ori_module(laf1, im1)
    
            desc1 = self.desc(im1, kps1).squeeze(0)

        with torch.inference_mode():
            im2 = load_to_tensor(args['im2']).to(torch.float)
            kpts, responses = hz.hz_plus(im2, output_format='laf', block_mem=self.block_memory, max_max_pts=self.max_pts)
            kp2 = KF.ellipse_to_laf(kpts[None]).to(torch.float)
            kp2 = KF.scale_laf(kp2, self.scale_laf)
                
        with torch.inference_mode():
            im2 = K.io.load_image(args['im2'], K.io.ImageLoadType.GRAY32, device=device).unsqueeze(0)
                   
            laf2 = self.aff_module(kp2, im2)
            kps2 = self.ori_module(laf2, im2)
    
            desc2 = self.desc(im2, kps2).squeeze(0)

        with torch.inference_mode():
            val, idxs = K.feature.match_smnn(desc1, desc2, self.th)

        pt1 = None
        pt2 = None

        kps1 = kps1.squeeze().detach()[idxs[:, 0]].to(device)
        kps2 = kps2.squeeze().detach()[idxs[:, 1]].to(device)

        pt1, pt2, Hs_laf = refinement_laf(None, None, data1=kps1, data2=kps2, img_patches=False)

        return {'pt1': pt1, 'pt2': pt2, 'kp1': kps1, 'kp2': kps2, 'Hs': Hs_laf, 'val': val}


class hz_hardnet_module:
    def __init__(self, **args):
        self.upright = False
        self.affine = False
        self.th = 0.99
        self.max_pts = 8000
        self.block_memory = 16*10**6 
        self.scale_laf = 1.0

        for k, v in args.items():
           setattr(self, k, v)

        with torch.inference_mode():
            desc = K.feature.HardNet(pretrained=True).to(device)
            self.desc = K.feature.LAFDescriptor(patch_descriptor_module=desc)

            if not self.upright:
                self.ori_module = K.feature.LAFOrienter(angle_detector=K.feature.OriNet(pretrained=True).to(device))
            else:
                self.ori_module = K.feature.PassLAF()
            
            if self.affine:
                self.aff_module =  K.feature.LAFAffNetShapeEstimator(pretrained=True).to(device)
            else:
                self.aff_module = K.feature.PassLAF()

                
    def get_id(self):
        return ('hz_hardnet_upright_' + str(self.upright) + '_th_' + str(self.th) + '_nfeat_' + str(self.max_pts) + '_scale_' + str(self.scale_laf) + '_affine_' + str(self.affine)).lower()


    def run(self, **args):

        with torch.inference_mode():
            im1 = load_to_tensor(args['im1'], grayscale=True).to(torch.float)
            kpts, responses = hz.hz(im1, output_format='laf', block_mem=self.block_memory, max_max_pts=self.max_pts)
            kp1 = KF.ellipse_to_laf(kpts[None]).to(torch.float)
            kp1 = KF.scale_laf(kp1, self.scale_laf)

        with torch.inference_mode():
            im1 = K.io.load_image(args['im1'], K.io.ImageLoadType.GRAY32, device=device).unsqueeze(0)
                   
            laf1 = self.aff_module(kp1, im1)
            kps1 = self.ori_module(laf1, im1)
    
            desc1 = self.desc(im1, kps1).squeeze(0)

        with torch.inference_mode():
            im2 = load_to_tensor(args['im2'], grayscale=True).to(torch.float)
            kpts, responses = hz.hz(im2, output_format='laf', block_mem=self.block_memory, max_max_pts=self.max_pts)
            kp2 = KF.ellipse_to_laf(kpts[None]).to(torch.float)
            kp2 = KF.scale_laf(kp2, self.scale_laf)
                            
        with torch.inference_mode():
            im2 = K.io.load_image(args['im2'], K.io.ImageLoadType.GRAY32, device=device).unsqueeze(0)
                   
            laf2 = self.aff_module(kp2, im2)
            kps2 = self.ori_module(laf2, im2)
    
            desc2 = self.desc(im2, kps2).squeeze(0)

        with torch.inference_mode():
            val, idxs = K.feature.match_smnn(desc1, desc2, self.th)

        pt1 = None
        pt2 = None

        kps1 = kps1.squeeze().detach()[idxs[:, 0]].to(device)
        kps2 = kps2.squeeze().detach()[idxs[:, 1]].to(device)

        pt1, pt2, Hs_laf = refinement_laf(None, None, data1=kps1, data2=kps2, img_patches=False)

        return {'pt1': pt1, 'pt2': pt2, 'kp1': kps1, 'kp2': kps2, 'Hs': Hs_laf, 'val': val}


class sift_hz_plus_hardnet_module:
    def __init__(self, **args):
        self.upright = False
        self.affine = False
        self.th = 0.99
        self.max_pts = 8000
        self.num_features = 8000
        self.block_memory = 16*10**6 

        for k, v in args.items():
           setattr(self, k, v)

        with torch.inference_mode():
            self.sift = sift_hardnet_module(**args)
            self.hz_plus = hz_plus_hardnet_module(**args)
            self.hz_plus.scale_laf = 4.0


    def get_id(self):
        return ('sift_hz_plus_hardnet_upright_' + str(self.upright) + '_th_' + str(self.th)  + '_affine_' + str(self.affine)).lower()


    def run(self, **args):
        sift_ = self.sift.run(**args)
        hz_plus_ = self.hz_plus.run(**args)
   
        to_return = {}

        to_return['pt1'] = torch.concatenate((sift_['pt1'], hz_plus_['pt1']), dim=0)
        to_return['pt2'] = torch.concatenate((sift_['pt2'], hz_plus_['pt2']), dim=0)

        to_return['kp1'] = torch.concatenate((sift_['kp1'], hz_plus_['kp1']), dim=0)
        to_return['kp2'] = torch.concatenate((sift_['kp2'], hz_plus_['kp2']), dim=0)

        to_return['Hs'] = torch.concatenate((sift_['Hs'], hz_plus_['Hs']), dim=0)
        to_return['val'] = torch.concatenate((sift_['val'], hz_plus_['val']), dim=0)
    
        return to_return


class sift_hz_plus_sgloh_blob_dtm_module:
    def __init__(self, **args):
        self.max_pts = 8000
        self.block_memory = 16*10**6 
        self.hz_scale_laf = 1.0
        self.sift_scale_laf = 1.0
        self.rot_mode = {'refine around dominant'} 
        self.matcher = {'Blob Matching'}
        self.dtm_only_spatial = False
        self.dtm_st = [1., 0.] 
        self.dtm_prepare_data = dtm.prepare_data_shaped
        self.poselib = False
        self.poselib_params = {            
            'max_iterations': 100000,
            'min_iterations': 50,
            'success_prob': 0.9999,
            'max_epipolar_error': 3,
            }
        self.ii = 0
        self.detectors = {'Hz+': 3.0, 'DoG': 6.0}

        for k, v in args.items():
           setattr(self, k, v)

        self.transform = transforms.Compose([
                transforms.Grayscale(),
                transforms.PILToTensor() 
                ]) 

        self.i01 = sgloh.dist_shift_table()

        self.dog = cv2.SIFT_create(nfeatures=self.max_pts, contrastThreshold=-10000, edgeThreshold=10000)


    def get_id(self):
        name = ''
        if 'DoG' in self.detectors:
            name = name + 'sift_'

        if 'Hz+' in self.detectors:
            name = name + 'hz_plus_'
        return (name + 'sgloh_blob_dtm_' + '_scale_hz_' + str(self.hz_scale_laf) + '_scale_sift_' + str(self.sift_scale_laf)).lower()


    def run(self, **args):                
        with torch.no_grad():        
            laf0 = torch.zeros((1, 0, 2, 3), device=device, dtype=torch.float)        
            laf1 = torch.zeros((1, 0, 2, 3), device=device, dtype=torch.float)        
            scale0 = torch.zeros((0), device=device, dtype=torch.float)
            scale1 = torch.zeros((0), device=device, dtype=torch.float)
    
            if 'Hz+' in self.detectors:
                hz0, _ = hz.hz_plus(hz.load_to_tensor(args['im1']).to(torch.float), output_format='laf', block_mem=self.block_memory, max_max_pts=self.max_pts)
                hz0 = KF.ellipse_to_laf(hz0[None]).to(device).to(torch.float)
                hz0 = KF.scale_laf(hz0, self.hz_scale_laf)   
                laf0 = torch.concat((laf0, hz0), dim=1)
                scale0 = torch.concat((scale0, torch.full((hz0.shape[1], ), 1 / self.detectors['Hz+'], device=device)))
    
                hz1, _ = hz.hz_plus(hz.load_to_tensor(args['im2']).to(torch.float), output_format='laf', block_mem=self.block_memory, max_max_pts=self.max_pts)
                hz1 = KF.ellipse_to_laf(hz1[None]).to(device).to(torch.float)                
                hz1 = KF.scale_laf(hz1, self.hz_scale_laf)   
                laf1 = torch.concat((laf1, hz1), dim=1)
                scale1 = torch.concat((scale1, torch.full((hz1.shape[1], ), 1 / self.detectors['Hz+'], device=device)))

            if 'DoG' in self.detectors:        
                dog0 = laf_from_opencv_kpts(self.dog.detect(cv2.imread(args['im1'], cv2.IMREAD_GRAYSCALE), None), device=device).to(torch.float)
                dog0 = KF.scale_laf(dog0, self.sift_scale_laf)   
                laf0 = torch.concat((laf0, dog0), dim=1)
                scale0 = torch.concat((scale0, torch.full((dog0.shape[1], ), 1 / self.detectors['DoG'], device=device)))

                dog1 = laf_from_opencv_kpts(self.dog.detect(cv2.imread(args['im2'], cv2.IMREAD_GRAYSCALE), None), device=device).to(torch.float)
                dog1 = KF.scale_laf(dog1, self.sift_scale_laf)   
                laf1 = torch.concat((laf1, dog1), dim=1)
                scale1 = torch.concat((scale1, torch.full((dog1.shape[1], ), 1 / self.detectors['DoG'], device=device)))
                                                            
            im0 = Image.open(args['im1'])
            timg0 = self.transform(im0).type(torch.float16).to(device)
    
            im1 = Image.open(args['im2'])
            timg1 = self.transform(im1).type(torch.float16).to(device)
    
            i0, i1 = self.i01
    
            if 'SIFT' in self.rot_mode:
                desc0_base = sgloh.sift(args['im1'], laf0)
                desc1_base = sgloh.sift(args['im2'], laf1)
    
                kp0, _, _ = sgloh.laf2homo(laf0.squeeze(0))
                kp1, _, _ = sgloh.laf2homo(laf1.squeeze(0))
    
                vtable = None
            else:
                laf0 = KF.set_laf_orientation(laf0, torch.zeros((laf0.shape[0], laf0.shape[1], 1), device=device))
                kp0, H0, s0 = sgloh.laf2homo(laf0.squeeze(0))               
                Hs0 = H0.to(device)
                scale0[scale0.isnan()] = 1 / s0[scale0.isnan()]
                sscale0 = s0 * scale0
                sscale0[sscale0 < 1] = 1
                Hs0[:, :2, :] = Hs0[:, :2, :] * (sscale0**2).unsqueeze(1).unsqueeze(1) 
                patch0 = sgloh.prepare_patch(timg0, kp0.to(device), Hs0.to(device))
                desc0 = sgloh.sgloh(patch0)
                  
                laf1 = KF.set_laf_orientation(laf1, torch.zeros((laf1.shape[0], laf1.shape[1], 1), device=device))        
                kp1, H1, s1 = sgloh.laf2homo(laf1.squeeze(0))
                Hs1 = H1.to(device)
                scale1[scale1.isnan()] = 1 / s1[scale1.isnan()]
                sscale1 = s1 * scale1
                sscale1[sscale1 < 1] = 1
                Hs1[:, :2, :] = Hs1[:, :2, :] * (sscale1**2).unsqueeze(1).unsqueeze(1)
                patch1 = sgloh.prepare_patch(timg1, kp1.to(device), Hs1.to(device))
                desc1 = sgloh.sgloh(patch1)
                
                if 'refine around dominant' in self.rot_mode:
                    vtable, itable, rot, h = sgloh.refined_sgloh_dist(desc0, desc1, i0)
                elif 'best patch match' in self.rot_mode:
                    vtable, itable = sgloh.sgloh_dist(desc0, desc1)
                else:
                    vtable = None
                    desc0 = sgloh.sgloh(patch0)
                    desc1 = sgloh.sgloh(patch1)
                    desc0_base = sgloh.sgloh_rot(desc0, 0, i0, i1)
                    desc1_base = sgloh.sgloh_rot(desc1, self.rot_mode['fixed'], i0, i1)
                
            if 'Blob Matching' in self.matcher:    
                if ('refine around dominant' in self.rot_mode) or ('best patch match' in self.rot_mode):
                    desc0_base = None
                    desc1_base = None
    
                m_idx, m_val = dtm.blob_matching(kp0, kp1, desc0_base, desc1_base, device='cpu', m=vtable)
                m_idx = m_idx.to(device)
                m_val = m_val.to(device)
                m_mask = torch.ones(m_val.shape[0], device=device, dtype=torch.bool)
            else:    
                if ('refine around dominant' in self.rot_mode) or ('best patch match' in self.rot_mode):
                    # actually is dummy
                    desc0 = sgloh.sgloh(patch0)
                    desc1 = sgloh.sgloh(patch1)
                    desc0_base = sgloh.sgloh_rot(desc0, 0, i0, i1)
                    desc1_base = sgloh.sgloh_rot(desc1, 0, i0, i1)
    
                th = self.matcher['Mutual Nearest Neighbor (MNN)']
                m_val, m_idx = K.feature.match_smnn(desc0_base, desc1_base, th, dm=vtable)
                m_val = m_val.squeeze(1).to(device)
                m_idx = m_idx.to(device)
                m_mask = torch.ones(m_val.shape[0], device=device, dtype=torch.bool)
        
            match_data = {
                'img': (args['im1'], args['im2']),
                'kp': [kp0, kp1],
                'm_idx': m_idx,
                'm_val': m_val,
                'm_mask': m_mask,
                }
    
            if self.dtm_only_spatial: match_data['m_val'][:] = 1.0
    
            dtm_mask = dtm.dtm(match_data, show_in_progress=False, prepare_data=self.dtm_prepare_data) <= 0
    
            idx = m_idx.to('cpu').detach()
            pt0 = np.ascontiguousarray(kp0.to('cpu').detach())[idx[:, 0]]
            pt1 = np.ascontiguousarray(kp1.to('cpu').detach())[idx[:, 1]]   
            
            if self.poselib:
                F, info = poselib.estimate_fundamental(pt0[dtm_mask], pt1[dtm_mask], self.poselib_params, {})
                poselib_mask = info['inliers']
                sac_mask = np.copy(dtm_mask)
                sac_mask[dtm_mask] = poselib_mask
                             
                for i in range(self.ii):
                    match_data['m_val'][sac_mask] = 0
                    dtm_mask = dtm.dtm(match_data, show_in_progress=False, prepare_data=self.dtm_prepare_data) <= 0
                
                    idx = m_idx.to('cpu').detach()
                    pt0 = np.ascontiguousarray(kp0.to('cpu').detach())[idx[:, 0]]
                    pt1 = np.ascontiguousarray(kp1.to('cpu').detach())[idx[:, 1]]   
                    
                    F, info = poselib.estimate_fundamental(pt0[dtm_mask], pt1[dtm_mask], self.poselib_params, {})
                    poselib_mask = info['inliers']
                    sac_mask = np.copy(dtm_mask)
                    sac_mask[dtm_mask] = poselib_mask

                mask = dtm_mask & sac_mask
            else:
                mask = dtm_mask
                
        pt1 = None
        pt2 = None

        kps1 = laf0.squeeze(0)[m_idx[:, 0]][mask].detach().to(device)
        kps2 = laf1.squeeze(0)[m_idx[:, 1]][mask].detach().to(device)
        val = m_val[mask]

        pt1, pt2, Hs_laf = refinement_laf(None, None, data1=kps1, data2=kps2, img_patches=False)

        return {'pt1': pt1, 'pt2': pt2, 'kp1': kps1, 'kp2': kps2, 'Hs': Hs_laf, 'val': val}


class sift_hardnet_blob_dtm_module:
    def __init__(self, **args):
        self.upright = False
        self.affine = False
        self.th = 0.99
        self.num_features = 8000
        self.scale_laf = 1.0
        
        self.use_blob_matching = True
        self.blob_args = {'pf': -10,  # f = 10 with union
                          'pn': 5,    # f' = 5
                          'ps': 16,   # to = 10
                          'use_stats': True,
                          'out_idx': 10,
                          'distance': 'L2',
                          'ss': 1024, # split size
                          'same_order': True,    
                          'device': device, # preferred to avoid OOM
                          'm': None, # matrix distance instead of desc1, desc2
                          }

        self.use_dtm = True
        self.dtm_only_spatial = False        
        self.dtm_args ={ 'st': [1., 0.],
                        'prepare_data': dtm.prepare_data_shaped,
                        'full_dtm': True,
                        }

        for k, v in args.items():
           setattr(self, k, v)

        with torch.inference_mode():
            self.detector = cv2.SIFT_create(self.num_features, contrastThreshold=-10000, edgeThreshold=10000)

            desc = K.feature.HardNet(pretrained=True).to(device)
            self.desc = K.feature.LAFDescriptor(patch_descriptor_module=desc)

            if not self.upright:
                self.ori_module = K.feature.LAFOrienter(angle_detector=K.feature.OriNet(pretrained=True).to(device))
            else:
                self.ori_module = K.feature.PassLAF()

            if self.affine:
                self.aff_module =  K.feature.LAFAffNetShapeEstimator(pretrained=True).to(device)
            else:
                self.aff_module = K.feature.PassLAF()
                
    def get_id(self):
        use_dtm = '' if not self.use_dtm else 'dtm_'
        use_blob = '' if not self.use_blob_matching else 'blob_matching_'
        return ('sift_hardnet_upright_' + str(self.upright) + use_blob + use_dtm + '_th_' + str(self.th) + '_nfeat_' + str(self.num_features)).lower()


    def run(self, **args):

        im1 = cv2.imread(args['im1'], cv2.IMREAD_GRAYSCALE)
        kps1 = self.detector.detect(im1, None)

        idx = np.unique(np.asarray([[k.pt[0], k.pt[1]] for k in kps1]), axis=0, return_index=True)[1]
        kps1 = [kps1[ii] for ii in idx]
        for ii in range(len(kps1)):
            kps1[ii].angle = 0
                
        with torch.inference_mode():
            im1 = K.io.load_image(args['im1'], K.io.ImageLoadType.GRAY32, device=device).unsqueeze(0)
                   
            kp1 = laf_from_opencv_kpts(kps1, device=device)
            kp1 = KF.scale_laf(kp1, self.scale_laf)            
            laf1 = self.aff_module(kp1, im1)
            kps1 = self.ori_module(laf1, im1)
    
            descs1 = self.desc(im1, kps1).squeeze(0)

        im2 = cv2.imread(args['im2'], cv2.IMREAD_GRAYSCALE)
        kps2 = self.detector.detect(im2, None)

        idx = np.unique(np.asarray([[k.pt[0], k.pt[1]] for k in kps2]), axis=0, return_index=True)[1]
        kps2 = [kps2[ii] for ii in idx]
        for ii in range(len(kps2)):
            kps2[ii].angle = 0
                
        with torch.inference_mode():
            im2 = K.io.load_image(args['im2'], K.io.ImageLoadType.GRAY32, device=device).unsqueeze(0)
                   
            kp2 = laf_from_opencv_kpts(kps2, device=device)
            kp2 = KF.scale_laf(kp2, self.scale_laf)            
            laf2 = self.aff_module(kp2, im2)
            kps2 = self.ori_module(laf2, im2)
    
            descs2 = self.desc(im2, kps2).squeeze(0)

        pt1 = None
        pt2 = None
        
        kp1_ = kp1[:, :, :, 2].to(torch.float).squeeze(0)
        kp2_ = kp2[:, :, :, 2].to(torch.float).squeeze(0)
        
        if self.use_blob_matching:
            m_idx, m_val = dtm.blob_matching(kp1_, kp2_, descs1, descs2, **self.blob_args)
            m_idx = m_idx.to(device)
            m_val = m_val.to(device)
        else:
            with torch.inference_mode():
                m_val, m_idx = K.feature.match_smnn(descs1, descs2, self.th)
                m_val = m_val.squeeze().to(device)
                m_idx = m_idx.squeeze().to(device)

        if self.use_dtm:
            m_mask = torch.ones(m_val.shape[0], device=device, dtype=torch.bool)
            match_data = {
                'img': (args['im1'], args['im2']),
                'kp': [kp1_,  kp2_],
                'm_idx': m_idx,
                'm_val': m_val,
                'm_mask': m_mask,
            }
        
            if self.dtm_only_spatial: match_data['m_val'][:] = 1.0
        
            dtm_mask = dtm.dtm(match_data, show_in_progress=False, **self.dtm_args) <= 0
            m_idx = m_idx[dtm_mask]
            m_val = m_val[dtm_mask]
                
        kps1 = kps1.squeeze().detach()[m_idx[:, 0]].to(device)
        kps2 = kps2.squeeze().detach()[m_idx[:, 1]].to(device)

        pt1, pt2, Hs_laf = refinement_laf(None, None, data1=kps1, data2=kps2, img_patches=False)

        return {'pt1': pt1, 'pt2': pt2, 'kp1': kps1, 'kp2': kps2, 'Hs': Hs_laf, 'val': m_val}
