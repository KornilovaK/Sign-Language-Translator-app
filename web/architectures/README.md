# Архитектуры

Реестр MODELS в slovo_models.py связывает cnn, tcn и stgcn с классами PyTorch. Вход имеет форму [батч, кадры, 225]. Длины задаются отдельно. cnn.py содержит исходную CNN, slovo_models.py — TCN, stgcn.py — графовую сеть, temporal_pool.py — общее усреднение для клипов разной длины.
