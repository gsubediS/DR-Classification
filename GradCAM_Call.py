convolutional_model = model.get_layer('efficientnetb3')
last_layer = convolutional_model.get_layer('top_activation')

#create the model for gradcam
gradcam_model = keras.models.Model(model.input,
                                  [last_layer.output,
                                  model.output])

#for each image
img_path_array = get_img_path_array()
for img_path in img_path_array:
  img_tensor = get_image_tensor(img_path) #original image

  image_heatmap = return_heatmap(img_tensor)

  plt.imshow(image_heatmap[0])
  plt.show()
