import matplotlib.pyplot as plt

# C:\Users\USER\Desktop\Prediction-and-Classification-of-Batted-Ball-Events-based-on-Baseball-Players-Batting-Information\fliter_statistics
# manual create xls to calculate weight_score!
zones = [1,2,3,4,5,6,7,8,9,  11,12,13,14]
weight_score_L =\
     [0.625300014, 0.635602377, 0.546947083, 0.61446579, 0.726410012, 0.633333333, 0.4663773, 0.644223373, 0.710953907, 0.510627781, 0.411960133, 0.362445726, 0.543614458]



plt.scatter(zones, weight_score_L, c=weight_score_L, cmap='cool', vmin=0.3, vmax=0.8)  # 繪製散布圖，顏色使用 PiYG 的 colormap
plt.ylim([0.3, 0.8])
plt.colorbar(location="bottom")   # 加入 colorbar
plt.title("Hitting Zones versus Events (L stand)")
plt.savefig("zones_colormap_L_stand", bbox_inches='tight',dpi=300)
plt.show()

""""""

weight_score_LR =\
     [0.578608723, 0.667715238, 0.619732541, 0.642358214, 0.748985092, 0.645529834, 0.594086678, 0.671146438, 0.55430451, 0.458058794, 0.479430988, 0.451996012, 0.418561885]

plt.scatter(zones, weight_score_LR, c=weight_score_LR, cmap='cool', vmin=0.3, vmax=0.8)  # 繪製散布圖，顏色使用 PiYG 的 colormap
plt.ylim([0.3, 0.8])
plt.colorbar(location="bottom")   # 加入 colorbar
plt.title("Hitting Zones versus Events (LR stand)")
plt.savefig("zones_colormap_LR_stand", bbox_inches='tight',dpi=300)
plt.show()

""""""

weight_score_R =\
     [0.550766122, 0.690581522, 0.676467478, 0.663666947, 0.764777504, 0.65279879, 0.742921857, 0.691603351, 0.491515662, 0.425218734, 0.519111003, 0.591443139, 0.380441702]

plt.scatter(zones, weight_score_R, c=weight_score_R, cmap='cool', vmin=0.3, vmax=0.8)  # 繪製散布圖，顏色使用 PiYG 的 colormap
plt.ylim([0.3, 0.8])
plt.colorbar(location="bottom")   # 加入 colorbar
plt.title("Hitting Zones versus Events (R stand)")
plt.savefig("zones_colormap_R_stand", bbox_inches='tight',dpi=300)
plt.show()


