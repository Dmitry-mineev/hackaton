import os
os.environ["GDAL_CACHEMAX"] = "61440"
os.environ["GDAL_NUM_THREADS"] = "ALL_CPUS"

import torch
import subprocess
import json
import shutil
from pathlib import Path
import tempfile
import logging
import argparse
import re
import rasterio
import numpy as np
from rasterio.windows import Window
from rasterio.features import shapes
import geopandas as gpd
from shapely.geometry import shape
import segmentation_models_pytorch as smp
import geopandas as gpd
import pandas as pd
import time

INFERENCE_DEADLINE = None


save_tif = False
logging.basicConfig(level=logging.WARNING,format="%(message)s", handlers=[logging.StreamHandler()])
logger = logging.getLogger(__name__)

# === Загрузка модели ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint_path = "model/segformer_b1_epoch_140.pth"
model = smp.Segformer(
    encoder_name="mit_b1",
    encoder_weights=None,
    in_channels=17,
    classes=11,
    activation=None
)
checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
if torch.cuda.is_available():
    capability = torch.cuda.get_device_capability(device)
    if capability[0] >= 7:  # Поддержка FP16 (Volta и новее)
        model = model.half()  # Включаем FP16
model = model.to(device)
model.eval()

OUTPUT_ROOT = "tmp"  # выходная папка


FALLBACK_RESOLUTION = 0.25
MAX_SAT_IMAGES = 5
MAX_HIST_MAPS = 5



Path(OUTPUT_ROOT).mkdir(exist_ok=True)

# ==============================
# Вспомогательные функции 
# ==============================



def run_inference_on_vrt(vrt_path: Path, output_geojson: Path, region_name: str, model:torch.nn.Module, device: torch.device, sub_region_name: str | None = None,):
 
    
    TILE_SIZE = 1024
    OVERLAP = 512
    STRIDE = TILE_SIZE - OVERLAP
    BATCH_SIZE = 1
    THRESHOLDS = [0.972068190110437, 0.9495959904035776, 0.9534589465032705, 0.44149125941560347, 0.9626825371238343, 0.9184588330856833, 0.8240592030640352, 0.7180166009668546, 0.5073992014062857, 0.2183860834378526, 0.8499319390032096]
    CLASSES = ["selishcha", "kurgany", "karavannye_puti", "fortifikatsii", "gorodishcha",
               "arkhitektury", "pashni", "dorogi", "yamy", "inoe", "mezha"]
    MIN_AREAS = {"selishcha":476, "kurgany":74, "fortifikatsii":154, "gorodishcha":902,
             "arkhitektury":89, "pashni":404, "dorogi":244, "yamy":18, "inoe":157}
    MAX_AREAS = {"selishcha":10000, "kurgany":25000, "fortifikatsii":30000, "gorodishcha":50000,
             "arkhitektury":np.inf, "pashni":np.inf, "dorogi":np.inf, "yamy":1000, "inoe":np.inf}

    # === TTA (Test-Time Augmentation) ===
    def tta_augment(tensor):
        """Возвращает список тензоров: исходный + отражения"""
        return [
            tensor,                                    # 0: исходный
            torch.flip(tensor, [-1]),                 # 1: горизонтально    
        ]

    def tta_deaugment(preds):
        # preds[0]: оригинал, preds[1]: flipped
        restored = torch.flip(preds[1], [-1])  # вернули обратно
        return (preds[0] + restored) / 2       # усреднили
        
    use_tta = False
 
    mean = np.array([14.14725779723376, 13.856555863345664, 27.14301877114922, 11.505702438391745, 11.709210478638608, 12.278348122164607, 11.892047021227578, 10.514985057276984, 2.0778588549544414, 38.44467159267515, 17.928434528348347, 0.7818640905742844, 0.6399905808890859, 0.7202850219483177], dtype=np.float32)
    std = np.array([39.23531979436351, 38.70184548571905, 64.43857125453819, 27.930782694071453, 21.97183766024342, 23.88373742414283, 25.356770901264937, 20.675166848375554, 19.64599145512923, 62.7836772000268, 50.71106344753641, 10.9651244845632, 9.612525260804835, 10.169129038798165], dtype=np.float32)
    
    std[std == 0] = 1.0

    # === Этап 1: Векторизация по тайлам ===
    all_features = []
    with rasterio.open(vrt_path) as src:
        width, height = src.width, src.height
        crs = src.crs
        
        global INFERENCE_DEADLINE
        if INFERENCE_DEADLINE is not None and time.time() >= INFERENCE_DEADLINE:
            logger.warning(f"⏰ Нет времени на инференс {vrt_path.name} — пропускаем.")
            return False

        batch_tiles = []
        batch_windows = []
        batch_coords = []

        # Рассчитываем шаги по x и y
        x_steps = range(0, width, STRIDE)
        y_steps = range(0, height, STRIDE)

        for y in y_steps:
            for x in x_steps:
                if INFERENCE_DEADLINE is not None and time.time() >= INFERENCE_DEADLINE:
                    logger.warning("⏰ Превышено время инференса (27 мин). Прерываем обработку тайлов.")
                    break

                # Определяем размер окна: не больше оставшейся области
                win_w = min(TILE_SIZE, width - x)
                win_h = min(TILE_SIZE, height - y)

                # Читаем тайл
                tile = src.read(window=Window(x, y, win_w, win_h))

                # Паддинг до TILE_SIZE × TILE_SIZE
                padded = np.zeros((14, TILE_SIZE, TILE_SIZE), dtype=tile.dtype)
                padded[:, :win_h, :win_w] = tile

                # Маски (как у вас)
                lidar_mask = (np.any(padded[:4] != 0, axis=0)).astype(np.float32)[None, :, :]
                sat_mask = (np.any(padded[4:9] != 0, axis=0)).astype(np.float32)[None, :, :]
                hist_mask = (np.any(padded[9:14] != 0, axis=0)).astype(np.float32)[None, :, :]

                # Нормализация
                padded = (padded.astype(np.float32) - mean[:, None, None]) / std[:, None, None]
                tile_17 = np.concatenate([padded, lidar_mask, sat_mask, hist_mask], axis=0)

                batch_tiles.append(tile_17)
                batch_windows.append(Window(x, y, win_w, win_h))
                batch_coords.append((x, y, win_w, win_h))

                # Обработка батча
                if len(batch_tiles) == BATCH_SIZE:
                    batch_tensor = torch.from_numpy(np.stack(batch_tiles)).float().to(device)

                    
                    if next(model.parameters()).dtype == torch.float16:
                        batch_tensor = batch_tensor.half()

                    with torch.no_grad():
                        if use_tta:
                           
                            augmented_inputs = tta_augment(batch_tensor)
                            all_preds = []
                            for aug_input in augmented_inputs:
                                logits = model(aug_input)
                                probs = torch.sigmoid(logits)
                                all_preds.append(probs.cpu())
                            # Усредняем
                            probs_batch = tta_deaugment(all_preds).numpy()
                        else:
                            # Без TTA — как раньше
                            probs_batch = torch.sigmoid(model(batch_tensor)).cpu().numpy()

                    for i in range(len(probs_batch)):
                        x_i, y_i, w_i, h_i = batch_coords[i]
                        window_i = batch_windows[i]
                        probs = probs_batch[i][:, :h_i, :w_i]
                        transform = src.window_transform(window_i)

                        for class_idx, class_name in enumerate(CLASSES):
                            if THRESHOLDS[class_idx] >= 1.0:
                                continue
                            prob_map = probs[class_idx]
                            binary = (prob_map >= THRESHOLDS[class_idx]).astype('uint8')
                            if binary.sum() == 0:
                                continue
                            for geom, _ in shapes(binary, mask=binary > 0, transform=transform):
                                try:
                                    shp = shape(geom)
                                    if shp.is_valid and not shp.is_empty:
                                        area = shp.area
                                        min_a = MIN_AREAS.get(class_name, 5)
                                        max_a = MAX_AREAS.get(class_name, np.inf)
                                        if min_a <= area <= max_a:
                                            props = {"class_name": class_name, "region_name": region_name}
                                            if sub_region_name is not None:
                                                props["sub_region_name"] = sub_region_name
                                            all_features.append({
                                                "type": "Feature",
                                                "properties": props,
                                                "geometry": geom
                                            })
                                except Exception:
                                    continue

                    batch_tiles.clear(); batch_windows.clear(); batch_coords.clear()
                    
            # Прерываем внешний цикл, если время вышло
            if INFERENCE_DEADLINE is not None and time.time() >= INFERENCE_DEADLINE:
                logger.warning("⏰ Превышено время инференса (27 мин). Прерываем обработку тайлов.")
                break

        # Обработка оставшегося батча (если есть)
        if batch_tiles:
            batch_tensor = torch.from_numpy(np.stack(batch_tiles)).float().to(device)

            
            if next(model.parameters()).dtype == torch.float16:
                batch_tensor = batch_tensor.half()

            with torch.no_grad():
                if use_tta:
                   
                    augmented_inputs = tta_augment(batch_tensor)
                    all_preds = []
                    for aug_input in augmented_inputs:
                        logits = model(aug_input)
                        probs = torch.sigmoid(logits)
                        all_preds.append(probs.cpu())
                    # Усредняем
                    probs_batch = tta_deaugment(all_preds).numpy()
                else:
                    # Без TTA — как раньше
                    probs_batch = torch.sigmoid(model(batch_tensor)).cpu().numpy()

            for i in range(len(probs_batch)):
                x_i, y_i, w_i, h_i = batch_coords[i]
                window_i = batch_windows[i]
                probs = probs_batch[i][:, :h_i, :w_i]
                transform = src.window_transform(window_i)

                for class_idx, class_name in enumerate(CLASSES):
                    if THRESHOLDS[class_idx] >= 1.0:
                        continue
                    prob_map = probs[class_idx]
                    binary = (prob_map >= THRESHOLDS[class_idx]).astype('uint8')
                    if binary.sum() == 0:
                        continue
                    for geom, _ in shapes(binary, mask=binary > 0, transform=transform):
                        try:
                            shp = shape(geom)
                            if shp.is_valid and not shp.is_empty:
                                area = shp.area
                                min_a = MIN_AREAS.get(class_name, 5)
                                max_a = MAX_AREAS.get(class_name, np.inf)
                                if min_a <= area <= max_a:
                                    props = {"class_name": class_name, "region_name": region_name}
                                    if sub_region_name is not None:
                                        props["sub_region_name"] = sub_region_name
                                    all_features.append({
                                        "type": "Feature",
                                        "properties": props,
                                        "geometry": geom
                                    })
                        except Exception:
                            continue

    if not all_features:
        logger.warning(f"⚠️ Нет объектов для {vrt_path}")
        return False

    # Сохранение временного GeoJSON
    temp_geojson = output_geojson.with_name(output_geojson.stem + "_temp.geojson")
    gdf_temp = gpd.GeoDataFrame.from_features(all_features, crs=crs)
    gdf_temp.to_file(temp_geojson, driver="GeoJSON")

    # === Этап 2: Объединение полигонов ===
    gdf = gpd.read_file(temp_geojson)
    if gdf.crs.is_geographic:
        raise ValueError("Ожидалась проекция в метрах (UTM), но CRS географическая!")

    CLASS_BUFFERS = {
        "yamy": 4.005529630541853, "kurgany": 9.037773648451218, "arkhitektury": 1.9003171048643672, "inoe": 8.885038688557252,
        "selishcha": 3.327218785599586, "fortifikatsii": 13.786283181656628, "dorogi": 8.503110419322917, "karavannye_puti" : 8.503110419322917,
        "gorodishcha": 19.50369520454515, "pashni": 11.797594222084191, "mezha": 4.005529630541853,
    }

    final_features = []
    for class_name, group in gdf.groupby("class_name"):
        # 🔥 ПРОВЕРКА ВРЕМЕНИ: если время вышло — выходим из цикла
        if INFERENCE_DEADLINE is not None and time.time() >= INFERENCE_DEADLINE:
            logger.warning("⏰ Превышено время инференса (27 мин). Прерываем объединение.")
            break

        buffer_dist = CLASS_BUFFERS.get(class_name, 3.0)
        try:
            buffered = group.buffer(buffer_dist)
            merged = buffered.union_all()
            if merged.is_empty:
                continue

            # разбиваем MultiPolygon на отдельные Polygon
            geoms = []
            if merged.geom_type == "Polygon":
                geoms = [merged]
            elif merged.geom_type.startswith("Multi"):
                # Разбиваем MultiPolygon на список Polygon
                geoms = list(merged.geoms)
            else:
                continue  # пропускаем, если не Polygon и не MultiPolygon

            # Обратно уменьшаем буфер
            geoms = [g.buffer(-buffer_dist) for g in geoms]
            geoms = [g for g in geoms if not g.is_empty and g.area > 0]

            #  MultiPolygon, если они снова появились
            final_geoms = []
            for g in geoms:
                if g.geom_type == "Polygon":
                    final_geoms.append(g)
                elif g.geom_type.startswith("Multi"):
                    final_geoms.extend(list(g.geoms))
                # else: пропускаем, если не Polygon

            geoms = final_geoms

            min_a = MIN_AREAS.get(class_name, 5)
            max_a = MAX_AREAS.get(class_name, np.inf)
            for g in geoms:
                #  если время вышло — выходим из внутреннего цикла
                if INFERENCE_DEADLINE is not None and time.time() >= INFERENCE_DEADLINE:
                    logger.warning("⏰ Превышено время инференса (27 мин). Прерываем обработку геометрий.")
                    break

                if min_a <= g.area <= max_a:
                    # Определяем EPSG-код исходной CRS (до перевода в 4326)
                    original_epsg = gdf.crs.to_epsg()
                    if original_epsg is None:
                        # fallback, если не удалось определить EPSG
                        original_crs_str = str(gdf.crs)
                        crs_str = "urn:ogc:def:crs:OGC:1.3:CRS84"  # стандартный для EPSG:4326 в GeoJSON
                    else:
                        original_crs_str = f"urn:ogc:def:crs:EPSG::{original_epsg}"
                        crs_str = "urn:ogc:def:crs:EPSG::3857"

                    props = {
                        "class_name": class_name,
                        "region_name": region_name,
                        "sub_region_name": sub_region_name or "",  # пустая строка, если None
                        "original_crs": original_crs_str,
                        "crs": crs_str
                    }
                    final_features.append({
                        "type": "Feature",
                        "properties": props,
                        "geometry": g
                    })
        except Exception as e:
            logger.error(f"Ошибка при объединении {class_name}: {e}")
    if final_features:
        # Создаём GeoDataFrame с исходной (проекционной) CRS
        final_gdf = gpd.GeoDataFrame.from_features(final_features, crs=gdf.crs)
        final_gdf['geometry'] = final_gdf.buffer(0)

        if final_gdf.crs != "EPSG:3857":
            final_gdf = final_gdf.to_crs("EPSG:3857")

        final_gdf.to_file(output_geojson, driver="GeoJSON")
        logger.info(f"✅ GeoJSON сохранён: {output_geojson}")
        return True
    else:
        logger.warning(f"⚠️ Нет объектов после объединения для {vrt_path}")
        return False

def get_band_max(filename, band_index):
    with rasterio.open(filename) as src:
        # rasterio использует 1-based индексацию для band (как GDAL)
        band_data = src.read(band_index)
        # Игнорируем nodata, если задано
        if src.nodata is not None:
            band_data = band_data[band_data != src.nodata]
        return float(np.nanmax(band_data))


def run_cmd(cmd, desc=""):
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return True
    except subprocess.CalledProcessError as e:
        cmd_str = " ".join(cmd) if isinstance(cmd, list) else str(cmd)
        stderr_msg = e.stderr.strip() if e.stderr else "Нет stderr"
        logger.error("❌ Ошибка выполнения команды: %s", cmd_str)
        logger.error("❌ stderr: %s", stderr_msg)
        return False
    except FileNotFoundError:
        cmd_str = " ".join(cmd) if isinstance(cmd, list) else str(cmd)
        logger.error("❌ Команда не найдена: %s", cmd_str)
        return False

def get_target_crs_from_site_name(site_name: str, site_dir: Path, default_crs: str = "EPSG:32636") -> str:
    utm_json_path = site_dir / "UTM.json"
    
    if not utm_json_path.is_file():
        logger.warning(f"   ⚠️ Файл UTM.json не найден в {site_dir}. Используется {default_crs}")
        return default_crs

    try:
        with open(utm_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # Приоритет: поле "crs"
        if "crs" in data and isinstance(data["crs"], str):
            crs_urn = data["crs"].strip()
            # Преобразуем urn:ogc:def:crs:EPSG::32636 → EPSG:32636
            if crs_urn.startswith("urn:ogc:def:crs:EPSG::"):
                epsg_code = crs_urn.split("::")[-1]
                if epsg_code.isdigit():
                    crs = f"EPSG:{epsg_code}"
                    logger.info(f"   ✅ CRS из utm.json (URN): {crs}")
                    return crs
                else:
                    logger.warning(f"   ⚠️ Некорректный EPSG в URN: {crs_urn}")
            elif crs_urn.startswith("EPSG:"):
                # Уже в правильном формате
                logger.info(f"   ✅ CRS из utm.json: {crs_urn}")
                return crs_urn
            else:
                logger.warning(f"   ⚠️ Неизвестный формат CRS в utm.json: {crs_urn}")
        
        # Альтернатива: извлечь из "utm": "36N"
        if "utm" in data and isinstance(data["utm"], str):
            utm_str = data["utm"].strip().upper()
            match = re.match(r"^(\d+)", utm_str)
            if match:
                zone = int(match.group(1))
                if 1 <= zone <= 60:
                    crs = f"EPSG:326{zone:02d}"
                    logger.info(f"   ✅ CRS из поля 'utm': {utm_str} → {crs}")
                    return crs
                else:
                    logger.warning(f"   ⚠️ Некорректная UTM-зона: {zone}")
    
    except Exception as e:
        logger.error(f"   ❌ Ошибка чтения {utm_json_path}: {e}")
    
    logger.warning(f"   ⚠️ Не удалось определить CRS из utm.json. Используется {default_crs}")
    return default_crs


def get_band_count(filepath):
    try:
        result = subprocess.run(["gdalinfo", "-json", str(filepath)], capture_output=True, text=True, check=True)
        info = json.loads(result.stdout)
        declared_bands = len(info.get("bands", []))
        if declared_bands == 0:
            return 0
        test_band = declared_bands
        test_output = "/vsimem/test_band_check.tif"
        cmd = ["gdal_translate", "-b", str(test_band), "-of", "GTiff", str(filepath), test_output]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            subprocess.run(["gdalmanage", "delete", test_output], capture_output=True)
            return declared_bands
        else:
            return declared_bands - 1 if declared_bands > 1 else 0
    except Exception as e:
        logger.warning(f"⚠️ Ошибка при проверке каналов {filepath}: {e}")
        return 0


def get_extent(filepath):
    info = json.loads(subprocess.run(["gdalinfo", "-json", str(filepath)], capture_output=True, text=True).stdout)
    gt = info["geoTransform"]
    w, h = info["size"]
    xmin = gt[0]
    ymax = gt[3]
    xmax = xmin + gt[1] * w
    ymin = ymax + gt[5] * h  
    return xmin, ymin, xmax, ymax



def reproject_or_assign_crs(input_path, output_path, target_crs):
    try:
        result = subprocess.run(
            ["gdalinfo", "-json", str(input_path)],
            capture_output=True, text=True, check=True
        )
        info = json.loads(result.stdout)
        
        # ПРОВЕРКА 1: есть ли geoTransform?
        geo_transform = info.get("geoTransform")
        if geo_transform is None:
            logger.info(f"   ⏭️ Пропускаем (нет geoTransform): {Path(input_path).name}")
            return

        #  ПРОВЕРКА 2: не "нулевой" ли он?
        if geo_transform == [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]:
            logger.info(f"   ⏭️ Пропускаем (геопривязка по умолчанию): {Path(input_path).name}")
            return

        # ПРОВЕРКА 3: адекватный ли размер пикселя?
        pixel_x = abs(geo_transform[1])  # ширина пикселя
        pixel_y = abs(geo_transform[5])  # высота пикселя

        # Допустимые значения: от 1 мм до 10 км 
        if pixel_x < 1e-6 or pixel_x > 1e5 or pixel_y < 1e-6 or pixel_y > 1e5:
            logger.warning(f"   ⚠️ Подозрительный размер пикселя ({pixel_x:.2e}, {pixel_y:.2e}) — пропускаем: {Path(input_path).name}")
            return
            
        # Извлекаем WKT
        crs_info = info.get("coordinateSystem", {})
        wkt = crs_info.get("wkt", "").strip()

        # ИСПРАВЛЕНИЕ ENGCRS
        if 'ENGCRS[' in wkt or 'EngineeringCRS' in wkt:
            #print(f"   🔄 Исправляем ENGCRS → {target_crs}: {input_path.name}")
            
            # Удаляем выходной файл, если существует
            output_path_obj = Path(output_path)
            if output_path_obj.exists():
                try:
                    output_path_obj.unlink()
                except Exception as e:
                    logger.warning(f"   ⚠️ Не удалось удалить существующий файл {output_path}: {e}")

            cmd = [
                "gdal_translate", "-a_srs", target_crs,
                "-of", "GTiff",
                "-co", "TILED=YES",
                "-co", "BLOCKXSIZE=256",
                "-co", "BLOCKYSIZE=256",
                "-co", "COMPRESS=LZW",
                "-co", "PREDICTOR=2",
                "-co", "NUM_THREADS=ALL_CPUS",
                str(input_path), str(output_path)
            ]
            success = run_cmd(cmd)
            if not success:
                logger.warning(f"⚠️ Не удалось исправить CRS для {input_path}")
            return

        # --- 
        crs_info = info.get("coordinateSystem", {})
        wkt = crs_info.get("wkt", "").strip()
        has_crs = bool(wkt)
        is_engineering_crs = 'ENGCRS[' in wkt or 'EngineeringCRS' in wkt

        if has_crs and not is_engineering_crs:
            # Перепроецируем
            cmd = [
                "gdalwarp", "-t_srs", target_crs,
                "-of", "GTiff",
                "-ot", "Byte",
                "-co", "TILED=YES",
                "-co", "BLOCKXSIZE=256",
                "-co", "BLOCKYSIZE=256",
                "-co", "COMPRESS=LZW",
                "-co", "PREDICTOR=2",
                "-co", "NUM_THREADS=ALL_CPUS",
                "-overwrite", "-multi", "-wo", "NUM_THREADS=ALL_CPUS",
                str(input_path), str(output_path)
            ]
            success = run_cmd(cmd)
            if not success:
                logger.warning(f"⚠️ Не удалось перепроецировать {input_path}. Копируем как есть.")
                shutil.copy2(input_path, output_path)
        else:
            # Назначаем CRS ТОЛЬКО если есть геопривязка (а она есть — мы уже проверили!)
            logger.info(f"   ℹ️ Назначаем CRS {target_crs} файлу с геопривязкой, но без CRS: {Path(input_path).name}")
            cmd = [
                "gdal_translate",
                "-a_srs", target_crs,
                "-of", "GTiff",
                "-co", "TILED=YES",
                "-co", "BLOCKXSIZE=256",
                "-co", "BLOCKYSIZE=256",
                "-co", "COMPRESS=LZW",
                "-co", "PREDICTOR=2",
                "-co", "NUM_THREADS=ALL_CPUS",
                str(input_path), str(output_path)
            ]
            success = run_cmd(cmd)
            if not success:
                shutil.copy2(input_path, output_path)

    except Exception as e:
        logger.warning(f"⚠️ Ошибка при обработке {input_path}: {e}")
        shutil.copy2(input_path, output_path)
        
    
def needs_transparency(filename):
    name_lower = filename.lower()
    return any(marker in name_lower for marker in ['_с.', '_сh.', '_c.', '_ch.'])

# ==============================
# 1. Обработка LiDAR → 4-канальный файл
# ==============================
def find_lidar_folder(site_path):
    keywords = ['лидар', 'lidar', 'li', 'hillshade', 'хилшейд', 'карты']
    for root, dirs, files in os.walk(site_path):
        if any(kw in str(root).lower() for kw in keywords):
            tif_files = [f for f in files if f.lower().endswith(('.tif', '.tiff'))]
            if tif_files:
                return root
    return None

def process_lidar(input_dir, output_dir, target_crs):
    logger.info("🔄 Обработка LiDAR хилшейдов...")
    lidar_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.tif', '.tiff'))]
    if not lidar_files:
        logger.warning("⚠️ LiDAR файлы не найдены.")
        return None

    temp_dir = output_dir / "temp_lidar"
    temp_dir.mkdir(exist_ok=True)

    patterns = {
        'c': ['_c.tif', '_с.tif'],
        'ch': ['_ch.tif', '_сh.tif'],
        'g': ['_g.tif'],
        'i': ['_i.tif']
    }

    channel_file_groups = {}
    for key, suffixes in patterns.items():
        matched_files = []
        for f in lidar_files:
            if any(f.lower().endswith(s) for s in suffixes):
                matched_files.append(os.path.join(input_dir, f))
        channel_file_groups[key] = matched_files

    if not any(channel_file_groups.values()):
        logger.warning("⚠️ Ни один LiDAR-канал не найден.")
        return None

    final_channel_files = []
    ref_info = None

    for key in ['c', 'ch', 'g', 'i']:
        files = channel_file_groups.get(key, [])
        if not files:
            final_channel_files.append(None)
            continue

        if len(files) == 1:
            mosaic_path = Path(files[0])
        else:
            mosaic_vrt = temp_dir / f"{key}_mosaic.vrt"
            mosaic_tif = temp_dir / f"{key}_mosaic.tif"
            if not run_cmd(["gdalbuildvrt", str(mosaic_vrt)] + files):
                logger.warning(f"⚠️ Не удалось создать VRT для канала {key}")
                final_channel_files.append(None)
                continue
                
                
            if not run_cmd([
                "gdal_translate",
                "-of", "GTiff",
                "-co", "TILED=YES",
                "-co", "BLOCKXSIZE=256",
                "-co", "BLOCKYSIZE=256",
                "-co", "COMPRESS=LZW",
                "-co", "PREDICTOR=2",
                "-co", "NUM_THREADS=ALL_CPUS",
                str(mosaic_vrt),
                str(mosaic_tif)
            ]):
                
                logger.warning(f"⚠️ Не удалось сконвертировать мозаику для канала {key}")
                final_channel_files.append(None)
                continue
            mosaic_path = mosaic_tif

        filename = mosaic_path.name
        name, ext = os.path.splitext(filename)
        temp_gray = temp_dir / f"{name}_gray{ext}"
        final_path = temp_dir / f"{key}_final{ext}"

        band_count = get_band_count(str(mosaic_path))
        if band_count >= 3:
            cmd = [
                "gdal_calc.py", "-A", str(mosaic_path), "--A_band=1",
                "-B", str(mosaic_path), "--B_band=2",
                "-C", str(mosaic_path), "--C_band=3",
                "--outfile", str(temp_gray),
                "--calc", "0.299*A + 0.587*B + 0.114*C",
                "--type", "Byte", "--overwrite", "--quiet"
            ]
            if not run_cmd(cmd):
                temp_gray = mosaic_path
            src_for_nodata = temp_gray
        else:
            src_for_nodata = mosaic_path

        if needs_transparency(filename):
            temp_nodata = temp_dir / f"{name}_nodata{ext}"
            if not run_cmd([
                "gdal_translate",
                "-a_nodata", "0",
                "-of", "GTiff",
                "-co", "TILED=YES",
                "-co", "BLOCKXSIZE=256",
                "-co", "BLOCKYSIZE=256",
                "-co", "COMPRESS=LZW",
                "-co", "PREDICTOR=2",
                "-co", "NUM_THREADS=ALL_CPUS",
                str(src_for_nodata),
                str(temp_nodata)
            ]):
                # Если не удалось — копируем через gdal_translate (не shutil!)
                run_cmd([
                    "gdal_translate",
                    "-of", "GTiff",
                    "-co", "TILED=YES",
                    "-co", "BLOCKXSIZE=256",
                    "-co", "BLOCKYSIZE=256",
                    "-co", "COMPRESS=LZW",
                    "-co", "PREDICTOR=2",
                    "-co", "NUM_THREADS=ALL_CPUS",
                    str(src_for_nodata),
                    str(temp_nodata)
                ])
            src_clean = temp_nodata
        else:
            src_clean = temp_dir / f"{name}_clean{ext}"
            # ✅ Копируем через gdal_translate
            run_cmd([
                "gdal_translate",
                "-of", "GTiff",
                "-co", "TILED=YES",
                "-co", "BLOCKXSIZE=256",
                "-co", "BLOCKYSIZE=256",
                "-co", "COMPRESS=LZW",
                "-co", "PREDICTOR=2",
                "-co", "NUM_THREADS=ALL_CPUS",
                str(src_for_nodata),
                str(src_clean)
            ])
        
        # Теперь перепроецируем или назначаем CRS
        final_with_crs = temp_dir / f"{key}_crs{ext}"
        reproject_or_assign_crs(src_clean, final_with_crs, target_crs)
        final_channel_files.append(str(final_with_crs))

        if ref_info is None:
            try:
                result = subprocess.run(["gdalinfo", "-json", final_channel_files[-1]], capture_output=True, text=True, check=True)
                ref_info = json.loads(result.stdout)
            except Exception as e:
                logger.warning(f"⚠️ Не удалось получить геометрию из {final_channel_files[-1]}: {e}")

    real_files = [f for f in final_channel_files if f is not None]
    if not real_files:
        logger.warning("⚠️ Ни один LiDAR-канал не обработан.")
        return None

    if ref_info is None:
        ref_info = json.loads(subprocess.run(["gdalinfo", "-json", real_files[0]], capture_output=True, text=True).stdout)

    gt = ref_info["geoTransform"]
    w, h = ref_info["size"]
    xmin, ymax = gt[0], gt[3]
    xmax = xmin + gt[1] * w
    ymin = ymax + gt[5] * h

    for i, f in enumerate(final_channel_files):
        if f is None:
            empty_vrt = temp_dir / f"empty_{i}.vrt"
            _create_empty_vrt(empty_vrt, xmin, ymin, xmax, ymax, gt[1], -gt[5], target_crs)
            empty_tif = temp_dir / f"empty_{i}.tif"
            run_cmd([
                "gdal_translate",
                "-of", "GTiff",
                "-co", "TILED=YES",
                "-co", "BLOCKXSIZE=256",
                "-co", "BLOCKYSIZE=256",
                "-co", "COMPRESS=LZW",
                "-co", "PREDICTOR=2",
                "-co", "NUM_THREADS=ALL_CPUS",
                str(empty_vrt),
                str(empty_tif)
            ])
            final_channel_files[i] = str(empty_tif)

    vrt_path = temp_dir / "lidar.vrt"
    if not run_cmd(["gdalbuildvrt", "-separate", str(vrt_path)] + final_channel_files):
        return None

    logger.info(f"✅ LiDAR готов (VRT): {vrt_path}")
    return str(vrt_path)

# ==============================
# 2. Спутник → 5-канальный grayscale стек
# ==============================
def find_satellite_folder(site_path):
    keywords = ['sat', 'спутник', 'src','rgb', 'or','ortho', 'orthophoto', 'planet', 'aerial']
    for root, dirs, files in os.walk(site_path):
        if any(kw in str(root).lower() for kw in keywords):
            tif_files = [f for f in files if f.lower().endswith(('.tif', '.tiff'))]
            if tif_files:
                return root
    return None

def process_satellite(input_dir, output_dir, target_crs):
    logger.info("🛰 Обработка спутниковых снимков...")

    input_path = Path(input_dir)
    for tif_file in input_path.rglob("*.tif"):
        aux_file = tif_file.with_suffix('.tif.aux.xml')
        if aux_file.exists():
            try:
                aux_file.unlink()
                logger.info(f"   🧹 Удалён: {aux_file.name}")
            except:
                pass

    all_tif_files = sorted([str(f) for f in input_path.rglob("*.tif")])
    if not all_tif_files:
        logger.warning("⚠️ Спутниковые снимки не найдены.")
        return None

    sat_files = []
    pansharp_file = None
    for f in all_tif_files:
        name_lower = Path(f).name.lower()
        if "pansharp" in name_lower or "паншарп" in name_lower:
            pansharp_file = f
            break

    if pansharp_file:
        sat_files.append(pansharp_file)
        logger.info(f" Pansharp добавлен: {Path(pansharp_file).name}")

    for f in all_tif_files:
        if f != pansharp_file:
            sat_files.append(f)
            if len(sat_files) >= MAX_SAT_IMAGES:
                break

    if not sat_files:
        sat_files = all_tif_files[:MAX_SAT_IMAGES]

    selected = sat_files[:MAX_SAT_IMAGES]
    temp_dir = output_dir / "temp_sat"
    temp_dir.mkdir(exist_ok=True)
    processed = []

    pansharp_file = None
    pansharp_band_count = 0
    for src in selected:
        filename = Path(src).stem
        if "pansharp" in filename.lower() or "паншарп" in filename.lower():
            bc = get_band_count(src)
            if bc >= 3:
                pansharp_file = src
                pansharp_band_count = bc
                break

    if pansharp_file:
        logger.info(f" Обработка pansharp ({pansharp_band_count} канала): {Path(pansharp_file).name}")
        filename = Path(pansharp_file).stem
        actual_bands = min(pansharp_band_count, 4)
        for i in range(1, actual_bands + 1):
            band_file = temp_dir / f"{filename}_band{i}.tif"
            
            max_val = get_band_max(pansharp_file, i)
            run_cmd(["gdal_translate", "-b", str(i), "-ot", "Byte", "-scale", '0', str(max_val), "0", "255", pansharp_file, str(band_file)])
            final_with_crs = temp_dir / f"{filename}_band{i}_crs.tif"
            reproject_or_assign_crs(band_file, final_with_crs, target_crs)
            processed.append(str(final_with_crs.resolve()))

    else:
        for src in selected:
            filename = Path(src).stem
            band_count = get_band_count(src)
            if band_count >= 3:
                temp_gray = temp_dir / f"{filename}_gray.tif"
                cmd = [
                    "gdal_calc.py", "-A", src, "--A_band=1",
                    "-B", src, "--B_band=2",
                    "-C", src, "--C_band=3",
                    "--outfile", str(temp_gray),
                    "--calc", "0.299*A + 0.587*B + 0.114*C",
                    "--type", "Byte", "--overwrite", "--quiet"
                ]
                if not run_cmd(cmd):
                    run_cmd(["gdal_translate", "-b", "1", "-ot", "Byte", src, str(temp_gray)])
                src_for_clean = temp_gray
            elif band_count == 1:
                src_for_clean = src
            else:
                continue

            # Присваиваем CRS исходному каналу
            final_with_crs = temp_dir / f"{filename}_final_crs.tif"
            reproject_or_assign_crs(src_for_clean, final_with_crs, target_crs)
            processed.append(str(final_with_crs.resolve()))

    if not processed:
        return None

    if len(processed) > MAX_SAT_IMAGES:
        processed = processed[:MAX_SAT_IMAGES]
    else:
        ref_path = processed[0]
        try:
            info = json.loads(subprocess.run(["gdalinfo", "-json", ref_path], capture_output=True, text=True).stdout)
            if "geoTransform" not in info:
                logger.error("❌ Нет геопривязки")
                return None
            gt = info["geoTransform"]
            w, h = info["size"]
            xmin, ymax = gt[0], gt[3]
            xmax = xmin + gt[1] * w
            ymin = ymax + gt[5] * h
        except Exception as e:
            logger.error(f"❌ Ошибка geoTransform: {e}")
            return None

        while len(processed) < MAX_SAT_IMAGES:
            empty_path = temp_dir / f"empty_sat_{len(processed)}.tif"
            empty_vrt = temp_dir / f"empty_sat_{len(processed)}.vrt"
            _create_empty_vrt(empty_vrt, xmin, ymin, xmax, ymax, gt[1], -gt[5], target_crs)
            run_cmd([
                "gdal_translate",
                "-of", "GTiff",
                "-co", "TILED=YES",
                "-co", "BLOCKXSIZE=256",
                "-co", "BLOCKYSIZE=256",
                "-co", "COMPRESS=LZW",
                "-co", "PREDICTOR=2",
                "-co", "NUM_THREADS=ALL_CPUS",
                str(empty_vrt),
                str(empty_path)
            ])
            processed.append(str(empty_path.resolve()))

    vrt_path = temp_dir / "sat.vrt"
    if not run_cmd(["gdalbuildvrt", "-separate", str(vrt_path)] + processed):
        return None

    logger.info(f"✅ Спутник готов (VRT): {vrt_path}")
    return str(vrt_path)
                
        

# ==============================
# 3. История → 5-канальный стек
# ==============================
def find_historic_folder(site_path):
    keywords = ['немец', 'ae', 'german', 'historic', 'истор', '194']
    for root, dirs, files in os.walk(site_path):
        if any(kw in str(root).lower() for kw in keywords):
            tif_files = [f for f in files if f.lower().endswith(('.tif', '.tiff'))]
            if tif_files:
                return root
    return None

def is_single_site(site_path):
    has_lidar = has_satellite = has_historic = False
    for root, dirs, files in os.walk(site_path):
        root_lower = root.lower()
        has_tif = any(f.lower().endswith(('.tif', '.tiff')) for f in files)
        if not has_tif:
            continue
        if any(kw in root_lower for kw in ['лидар', 'lidar', 'li', 'hillshade', 'хилшейд', 'карты']):
            has_lidar = True
        elif any(kw in root_lower for kw in ['немец', 'german', 'истор', 'historic', '194']):
            has_historic = True
        else:
            has_satellite = True

    data_types = sum([has_lidar, has_satellite, has_historic])
    if data_types >= 2:
        return True

    top_dirs = [d for d in Path(site_path).iterdir() if d.is_dir()]
    if len(top_dirs) >= 2:
        base_names = []
        for d in top_dirs:
            name = d.name
            cleaned = name
            for suffix in ['_FIN', '_FINAL', '_1', '_2', '_3', '_4', '_5', '_6', '_7', '_8', '_9']:
                if cleaned.endswith(suffix):
                    cleaned = cleaned[:-len(suffix)]
            base_names.append(cleaned)
        if len(set(base_names)) == 1 and base_names[0] != '':
            return False
    return True

def process_historic(input_dir, output_dir, target_crs):
    logger.info(f"📜 Обработка исторических карт...")
    hist_files = sorted([
        os.path.join(input_dir, f) for f in os.listdir(input_dir)
        if f.lower().endswith(('.tif', '.tiff'))
    ])
    if not hist_files:
        return None

    #   предварительная фильтрация по ENGCRS
    selected = hist_files[:MAX_HIST_MAPS]

    temp_dir = output_dir / "temp_hist"
    temp_dir.mkdir(exist_ok=True)
    processed = []

    for src in selected:
        filename = Path(src).stem
        temp_clean = temp_dir / f"{filename}_clean.tif"
        if run_cmd([
            "gdal_calc.py", "-A", src,
            "--outfile", str(temp_clean),
            "--calc", "A*(A>0)",
            "--NoDataValue", "0", "--type", "Byte", "--overwrite", "--quiet"
        ]):
            single_path = temp_dir / f"{filename}_single.tif"
            if run_cmd(["gdal_translate", "-b", "1", str(temp_clean), str(single_path)]):
                temp_clean = single_path

        final_with_crs = temp_dir / f"{filename}_final_crs.tif"
        reproject_or_assign_crs(temp_clean, final_with_crs, target_crs)

        #  проверка, что файл создан
        if final_with_crs.exists():
            processed.append(str(final_with_crs.resolve()))
        else:
            logger.info(f"   ⏭️ Историческая карта пропущена: {filename}")

    if not processed:
        logger.info("нет исторических карт с корректной геопривязкой")
        return None

    # Получаем геометрию из первого обработанного файла
    ref_path = processed[0]
    try:
        info = json.loads(subprocess.run(["gdalinfo", "-json", ref_path], capture_output=True, text=True).stdout)
        gt = info["geoTransform"]
        w, h = info["size"]
        xmin, ymax = gt[0], gt[3]
        xmax = xmin + gt[1] * w
        ymin = ymax + gt[5] * h
    except Exception as e:
        logger.error(f"❌ Ошибка при чтении геометрии исторической карты: {e}")
        return None

    # Дополняем до MAX_HIST_MAPS пустыми каналами
    while len(processed) < MAX_HIST_MAPS:
        empty_path = temp_dir / f"empty_hist_{len(processed)}.tif"
        empty_vrt = temp_dir / f"empty_hist_{len(processed)}.vrt"
        _create_empty_vrt(empty_vrt, xmin, ymin, xmax, ymax, gt[1], -gt[5], target_crs)
        run_cmd([
            "gdal_translate",
            "-of", "GTiff",
            "-co", "TILED=YES",
            "-co", "BLOCKXSIZE=256",
            "-co", "BLOCKYSIZE=256",
            "-co", "COMPRESS=LZW",
            "-co", "PREDICTOR=2",
            "-co", "NUM_THREADS=ALL_CPUS",
            str(empty_vrt),
            str(empty_path)
        ])
        processed.append(str(empty_path))

    vrt_path = temp_dir / "hist.vrt"
    if not run_cmd(["gdalbuildvrt", "-separate", str(vrt_path)] + processed):
        return None

    logger.info(f"✅ История готова (VRT): {vrt_path}")
    return str(vrt_path)


# ==============================
# 4. Объединение в 14-канальный файл с фиксированным разрешением
# ==============================
def align_and_merge(lidar_path, sat_path, hist_path, output_dir, target_crs, save_tif):
    logger.info("🌍 Приведение к общей сетке ")

    available_sources = []
    if lidar_path: available_sources.append(lidar_path)
    if sat_path: available_sources.append(sat_path)
    if hist_path: available_sources.append(hist_path)

    if not available_sources:
        logger.warning("⚠️ Нет данных для обработки.")
        return None

    # === 1. Определяем ОБЩИЙ ОХВАТ (union) всех источников ===
    extents = []
    for src in available_sources:
        try:
            xmin, ymin, xmax, ymax = get_extent(src)
            extents.append((xmin, ymin, xmax, ymax))
        except Exception as e:
            logger.warning(f"⚠️ Не удалось прочитать охват {src}: {e}")
            return None

    global_xmin = min(ext[0] for ext in extents)
    global_ymin = min(ext[1] for ext in extents)
    global_xmax = max(ext[2] for ext in extents)
    global_ymax = max(ext[3] for ext in extents)

    # === 2. Используем ФИКСИРОВАННОЕ разрешение ===
    res_x = res_y = FALLBACK_RESOLUTION  # ← ваша глобальная переменная

    logger.info(f"   📏 Общий охват: {global_xmin:.1f}, {global_ymin:.1f}, {global_xmax:.1f}, {global_ymax:.1f}")
    logger.info(f"   📐 Фиксированное разрешение: {res_x:.2f} м")

    width = max(1, int(round((global_xmax - global_xmin) / res_x)))
    height = max(1, int(round((global_ymax - global_ymin) / res_y)))
    
    total_pixels = width * height
    ram_bytes = total_pixels * 14  # 14 каналов, Byte
    ram_gb = ram_bytes / (1024 ** 3)

    logger.info(f"📊 Оценка RAM при полной загрузке: {ram_gb:.2f} ГБ")
     # === 2. Подготавливаем 14 выровненных каналов как VRT ===
    aligned_vrts = []

    def warp_to_vrt(src_path, band_count, base_idx):
        """Выравнивает все каналы источника к общей сетке и добавляет их в aligned_vrts."""
        for i in range(band_count):
            vrt = output_dir / f"aligned_ch_{base_idx + i}.vrt"
            cmd = [
                "gdalwarp", "-overwrite", "-of", "VRT",
                "-t_srs", target_crs,
                "-te", str(global_xmin), str(global_ymin), str(global_xmax), str(global_ymax),
                "-tr", str(res_x), str(res_y),
                "-r", "near",
                "-dstnodata", "0",
                "-ot", "Byte",
                "-wo", "INIT_DEST=0",
                "-multi", "-wo", "NUM_THREADS=ALL_CPUS",
                "-b", str(i + 1),
                src_path, str(vrt)
            ]
            if not run_cmd(cmd):
                logger.warning(f"⚠️ Ошибка при обработке канала {i+1} из {src_path}")
                return False
            aligned_vrts.append(str(vrt))
        return True

    def add_empty_channels(n):
        """Добавляет n пустых (нулевых) каналов как VRT."""
        for i in range(n):
            vrt = output_dir / f"aligned_ch_{len(aligned_vrts)}.vrt"
            _create_empty_vrt(vrt, global_xmin, global_ymin, global_xmax, global_ymax, res_x, res_y, target_crs)
            aligned_vrts.append(str(vrt))

    # LiDAR: 4 канала
    if lidar_path:
        if not warp_to_vrt(lidar_path, 4, len(aligned_vrts)):
            return None
    else:
        add_empty_channels(4)

    # Спутник: 5 каналов
    if sat_path:
        if not warp_to_vrt(sat_path, 5, len(aligned_vrts)):
            return None
    else:
        add_empty_channels(5)

    # История: 5 каналов
    if hist_path:
        if not warp_to_vrt(hist_path, 5, len(aligned_vrts)):
            return None
    else:
        add_empty_channels(5)

    assert len(aligned_vrts) == 14, f"Ожидалось 14 каналов, получено {len(aligned_vrts)}"

    # === 3. Сборка 14-канального VRT ===
    final_vrt = output_dir / "ml_input_14band.vrt"
    if not run_cmd(["gdalbuildvrt", "-separate",  str(final_vrt)] + aligned_vrts):
        logger.error("❌ Не удалось собрать финальный VRT")
        return None

    print (f'✅  vrt готов {final_vrt}')


    #ЕСЛИ НУЖЕН ТИФ
    if save_tif:
    # === Конвертация VRT → GeoTIFF ===
        final_tif = output_dir / "ml_input_14band.tif"
        if not run_cmd([
            "gdal_translate",
            "-of", "GTiff",
            "-a_nodata", "0",
            "-ot", "Byte",
            "-co", "COMPRESS=DEFLATE",
            "-co", "TILED=YES",
            "-co", "BIGTIFF=IF_SAFER",
            str(final_vrt),
            str(final_tif)
        ]):
            logger.error("❌ Не удалось сохранить GeoTIFF")
            return None

        logger.info(f"✅ GeoTIFF готов: {final_tif}")
        return str(final_tif)  # возвращаем TIF, если запрашивали
    else:
        return str(final_vrt)  # возвращаем VRT


def _create_empty_vrt(vrt_path, xmin, ymin, xmax, ymax, res_x, res_y, crs):
    """Создаёт самодостаточный VRT с нулевым каналом — БЕЗ записи на диск."""
    width = max(1, int(round((xmax - xmin) / res_x)))
    height = max(1, int(round((ymax - ymin) / res_y)))
    
    # Геотрансформ: xmin, xres, 0, ymax, 0, -yres
    geotransform = f"{xmin:.12f}, {res_x:.12f}, 0.0, {ymax:.12f}, 0.0, {-res_y:.12f}"
    
    # Экранируем CRS для XML
    crs_escaped = crs.replace("&", "&amp;").replace("<", "<").replace(">", ">")

    vrt_content = f"""<VRTDataset rasterXSize="{width}" rasterYSize="{height}">
  <SRS dataAxisToSRSAxisMapping="1,2">{crs_escaped}</SRS>
  <GeoTransform>{geotransform}</GeoTransform>
  <VRTRasterBand dataType="Byte" band="1">
    <NoDataValue>0</NoDataValue>
    <ColorInterp>Gray</ColorInterp>
    <ConstantRaster>
      <Value>0</Value>
    </ConstantRaster>
  </VRTRasterBand>
</VRTDataset>
"""
    with open(vrt_path, 'w', encoding='utf-8') as f:
        f.write(vrt_content)
    
# ==============================
# Поиск и обработка участков
# ==============================
def find_all_sites(root_path):
    site_dirs = []
    for item in Path(root_path).rglob("*"):
        if item.is_dir():
            tif_files = list(item.rglob("*.tif"))
            if tif_files and "output" not in str(item):
                site_dirs.append(item)
    site_dirs = sorted(set(site_dirs))
    final_sites = []
    for site in site_dirs:
        is_sub = False
        for other in site_dirs:
            if other != site and other in site.parents:
                is_sub = True
                break
        if not is_sub:
            final_sites.append(site)
    return final_sites

def _process_as_single_site(site_path, output_root, target_crs, save_tif, model, device):
    site_output_dir = Path(output_root) / site_path.name
    site_output_dir.mkdir(exist_ok=True)
    
   
    work_dir = site_output_dir

    lidar_dir = find_lidar_folder(str(site_path))
    historic_dir = find_historic_folder(str(site_path))
    satellite_dir = find_satellite_folder(str(site_path))
    
    logger.info(f"   → LiDAR: {lidar_dir or 'Не найден'}")
    logger.info(f"   → Спутник: {satellite_dir or 'Не найден'}")
    logger.info(f"   → История: {historic_dir or 'Не найдена'}")
    
    lidar_result = process_lidar(lidar_dir, work_dir, target_crs) if lidar_dir else None
    sat_result = process_satellite(satellite_dir, work_dir, target_crs) if satellite_dir else None
    hist_result = process_historic(historic_dir, work_dir, target_crs) if historic_dir else None
    
    final_path = align_and_merge(lidar_result, sat_result, hist_result, work_dir, target_crs, save_tif)
    
    if final_path:
        output_file = site_output_dir / f"{site_path.name}.vrt"
        shutil.copy2(final_path, output_file)
        logger.info(f"✅ Сохранено: {output_file}")

        geojson_path = site_output_dir / f"{site_path.name}.geojson"
        run_inference_on_vrt(
            vrt_path=output_file,
            output_geojson=geojson_path,
            region_name=site_path.name,
            sub_region_name=None,
            model=model,
            device=device
        )
    else:
        logger.error(f"❌ Не удалось обработать: {site_path}")

def _process_as_multiple_sites(site_path, output_root, target_crs, save_tif, model, device):
    for sub_dir in site_path.iterdir():
        if sub_dir.is_dir() and list(sub_dir.rglob("*.tif")):
            new_name = f"{site_path.name}_{sub_dir.name}"
            logger.info(f"   📂 Обработка подучастка: {new_name} (CRS: {target_crs})")
            
            sub_output_dir = Path(output_root) / new_name
            sub_output_dir.mkdir(exist_ok=True)
            
            # Рабочая папка = папка результата
            work_dir = sub_output_dir

            lidar_dir = find_lidar_folder(str(sub_dir))
            historic_dir = find_historic_folder(str(sub_dir))
            satellite_dir = find_satellite_folder(str(sub_dir))
            
            lidar_result = process_lidar(lidar_dir, work_dir, target_crs) if lidar_dir else None
            sat_result = process_satellite(satellite_dir, work_dir, target_crs) if satellite_dir else None
            hist_result = process_historic(historic_dir, work_dir, target_crs) if historic_dir else None
            
            final_path = align_and_merge(lidar_result, sat_result, hist_result, work_dir, target_crs, save_tif)

            if final_path:
                output_file = sub_output_dir / f"{new_name}.vrt"
                shutil.copy2(final_path, output_file)
                logger.info(f"✅ Сохранено: {output_file}")
                geojson_path = sub_output_dir / f"{new_name}.geojson"
                run_inference_on_vrt(
                    vrt_path=output_file,
                    output_geojson=geojson_path,
                    region_name=site_path.name,
                    sub_region_name=sub_dir.name,
                    model=model,
                    device=device
                )
            else:
                logger.error(f"❌ Не удалось обработать: {site_path}")

def process_single_site(site_path, output_root, save_tif, model, device):
    logger.info(f"🚀 Анализ участка: {site_path}")
    target_crs = get_target_crs_from_site_name(site_path.name, site_path)
    logger.info(f"   🌍 CRS для всего участка: {target_crs}")
    
    if is_single_site(site_path):
        logger.info("   📌 Определено: один участок")
        _process_as_single_site(site_path, output_root, target_crs, save_tif, model, device)
    else:
        logger.info("   📌 Определено: несколько подучастков")
        _process_as_multiple_sites(site_path, output_root, target_crs, save_tif, model, device)


def main():
    parser = argparse.ArgumentParser(description="Обработка геоданных участков.")
    parser.add_argument("dataset_path", help="Путь к папке с датасетом (входная директория)")
    parser.add_argument("output_dir", help="Путь к выходной папке для финального GeoJSON")
    args = parser.parse_args()

    SITE_ROOT = Path(args.dataset_path).resolve()
    if not SITE_ROOT.is_dir():
        logger.error(f"❌ Входная папка не существует: {SITE_ROOT}")
        return

    OUTPUT_ROOT = Path("tmp")
    OUTPUT_ROOT.mkdir(exist_ok=True)

    FINAL_OUTPUT_DIR = Path(args.output_dir).resolve()
    FINAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_OUTPUT_FILE = FINAL_OUTPUT_DIR / "result.geojson"

    logger.info(f"🔍 Поиск участков в: {SITE_ROOT}")
    site_paths = find_all_sites(SITE_ROOT)

    if not site_paths:
        logger.warning("⚠️ Участки не найдены.")
        # Создаём пустой GeoJSON
        empty_geojson = {
            "type": "FeatureCollection",
            "features": [],
            "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::3857"}}
        }
        with open(FINAL_OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(empty_geojson, f, ensure_ascii=False, indent=2)
        logger.info(f"✅ Создан пустой GeoJSON: {FINAL_OUTPUT_FILE}")
        return

    logger.info(f"📁 Найдено участков: {len(site_paths)}")

    # === УСТАНАВЛИВАЕМ ДЕДЛАЙН: 27 минут на инференс ===
    global INFERENCE_DEADLINE
    INFERENCE_DEADLINE = time.time() + 28 * 60

    all_geojsons = []

    for site_path in site_paths:
        # Проверяем, не кончилось ли время
        if INFERENCE_DEADLINE is not None and time.time() >= INFERENCE_DEADLINE:
            logger.warning("⏰ Время инференса (27 мин) истекло. Прекращаем обработку новых участков.")
            break

        try:
            process_single_site(site_path, OUTPUT_ROOT, save_tif=False, model=model, device=device)
            # Собираем все GeoJSON (включая частично обработанные)
            for gj in OUTPUT_ROOT.rglob("*.geojson"):
                if "temp" not in gj.stem and gj not in all_geojsons:
                    all_geojsons.append(gj)
        except Exception as e:
            logger.error(f"❌ Ошибка обработки {site_path}: {e}")

   
    try:
        logger.info("💾 Выполняется финальное объединение GeoJSON...")
        if all_geojsons:
            gdfs = []
            for gj in all_geojsons:
                try:
                    gdf = gpd.read_file(gj)
                    if not gdf.empty:
                        if gdf.crs is None:
                            gdf.crs = "EPSG:3857"
                        gdfs.append(gdf)
                except Exception as e:
                    logger.error(f"Ошибка чтения {gj}: {e}")

            if gdfs:
                final_gdf = pd.concat(gdfs, ignore_index=True)
                allowed_properties = {"class_name", "region_name", "sub_region_name", "original_crs", "crs"}
                cols_to_keep = [col for col in final_gdf.columns if col in allowed_properties or col == "geometry"]
                final_gdf = final_gdf[cols_to_keep].copy()
                final_gdf["fid"] = range(len(final_gdf))

                geojson_dict = json.loads(final_gdf.to_json(drop_id=True))
                geojson_dict.pop("crs", None)

                try:
                    content = json.dumps(geojson_dict, ensure_ascii=False, indent=2, allow_nan=False)
                except (MemoryError, OverflowError):
                    content = json.dumps(geojson_dict, ensure_ascii=False, separators=(',', ':'), allow_nan=False)

                with open(FINAL_OUTPUT_FILE, 'w', encoding='utf-8') as f:
                    f.write(content)
                logger.info(f"✅ Финальный GeoJSON сохранён: {FINAL_OUTPUT_FILE} ({len(final_gdf)} объектов)")
            else:
                raise ValueError("Нет валидных данных")
        else:
            raise ValueError("Нет GeoJSON файлов")
            
    except Exception as e:
        logger.warning(f"⚠️ Ошибка при объединении: {e}. Создаём пустой GeoJSON.")
        empty_geojson = {
            "type": "FeatureCollection",
            "features": [],
            "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::3857"}}
        }
        with open(FINAL_OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(empty_geojson, f, ensure_ascii=False, indent=2)
        logger.info(f"✅ Создан пустой GeoJSON: {FINAL_OUTPUT_FILE}")

    print(f"\n✅ Готово! Финальный GeoJSON: {FINAL_OUTPUT_FILE}")  


if __name__ == "__main__":
    main()
