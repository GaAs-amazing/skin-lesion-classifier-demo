"""
工具函数与常量配置：包含中英文标签映射、科普知识库以及通用辅助函数。
"""

# 4类病变类别中英文映射及简要科普
CLASS_INFO = {
    "nv": {
        "name_cn": "色素痣",
        "type": "良性病变",
        "description": "最常见的良性皮肤肿瘤，通常由黑色素细胞良性增生引起。绝大多数无需特殊治疗，建议定期观察形态、大小及色泽变化。"
    },
    "mel": {
        "name_cn": "黑色素瘤",
        "type": "高度恶性病变",
        "description": "一种恶性程度极高的皮肤癌，通常由恶性黑色素细胞异常增殖引起。早期手术切除治愈率高，若发现形状不对称、边缘不规则或颜色斑驳，请务必立即就医检查！"
    },
    "bkl": {
        "name_cn": "良性角化病变",
        "type": "良性病变",
        "description": "包括脂溢性角化病（老年斑）等，为表皮良性角化过度病变。常见于中老年人面部及躯干，一般对健康无直接威胁。"
    },
    "bcc": {
        "name_cn": "基底细胞癌",
        "type": "低度恶性病变",
        "description": "最常见的非黑色素瘤皮肤癌。生长缓慢，侵袭性较弱，极少转移，但若长期不处理会破坏周围皮肤组织，需及时手术切除。"
    }
}

CLASS_NAMES = ["nv", "mel", "bkl", "bcc"]
CLASS_TO_IDX = {cls_name: i for i, cls_name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: cls_name for i, cls_name in enumerate(CLASS_NAMES)}
