# Toprak Kalitesi Sınıflandırmasında GA ile Özellik Seçimi

Bu proje, `Soil-Climate-data.csv` veri seti üzerinde genetik algoritma kullanarak özellik seçimi yapar ve seçilen özelliklerle `Compatible` hedef değişkenini sınıflandırır. Veri setindeki hedef sütun doğrudan `Compatible` olduğu için proje sunumunda bunu "toprak kalitesi / uyumluluk sınıfı" olarak ifade edebilirsin.

## Proje Yapısı

- `main.py`: projeyi çalıştıran giriş dosyası
- `src/ga_soil_quality.py`: veri hazırlama, GA, sınıflandırma ve grafik üretimi
- `data/Soil-Climate-data.csv`: kullanılan veri seti
- `outputs/`: grafikler, CSV özetleri ve sonuçlar

## Çalıştırma

```bash
cd /Users/arsaylik/Desktop/toprak-kalitesi-ga-projesi
source .venv/bin/activate
python main.py
```

## Streamlit Sunumu

Proje ciktilarini slayt tarzi dinamik bir sunum olarak gostermek icin:

```bash
cd /Users/arsaylik/Desktop/toprak-kalitesi-ga-projesi
source .venv/bin/activate
streamlit run streamlit_app.py
```

Bu uygulama:

- proje ozetini
- gen ve kromozom mantigini
- caprazlama ve mutasyonu
- nesiller boyunca evrimi
- son metrikleri ve hata analizini

tek tek slayt akisi icinde sunar.

İstersen GA parametrelerini değiştirebilirsin:

```bash
python main.py --population-size 30 --generations 25 --mutation-rate 0.08 --crossover-rate 0.9
```

## Sunumda Anlatılacak Teknik Tasarım

### 1. Gen nedir, geni nasıl belirlediniz?

Bu projede **her gen bir girdi özelliğini temsil eder**. Toplam `10` adet aday özellik vardır:

1. `Crop_Type`
2. `Soil_Type`
3. `Farm_Size_Acres`
4. `Irrigation_Available`
5. `Soil_pH`
6. `Soil_Nitrogen`
7. `Soil_Organic_Matter`
8. `Temperature`
9. `Rainfall`
10. `Humidity`

Genetik algoritmalarda yaygın gösterim yaklaşımları:

1. **Binary kodlama**: gen `0` veya `1` olur.
2. **Integer / değer kodlama**: gen, bir sayı veya değer tutar.
3. **Permutation / sıra temelli kodlama**: genler bir sıralama yapısını temsil eder.

Bu projede **binary kodlama** kullanıldı. Çünkü problemimiz özellik seçimi problemidir ve her özellik için karar nettir:

- `1`: özellik seçildi
- `0`: özellik elendi

Şekil için: `outputs/chromosome_structure.png`

### 2. Kromozom nedir?

Kromozom, tüm genlerin birleşimidir. Yani burada bir birey şu şekilde temsil edilir:

`[1, 0, 1, 1, 0, 1, 0, 1, 1, 0]`

Bu ifade, bazı özelliklerin seçildiği bazı özelliklerin ise dışarıda bırakıldığı bir çözüm adayını gösterir.

Şekil için: `outputs/chromosome_structure.png`

### 3. İlk popülasyon nasıl belirlendi?

- Popülasyon boyutu varsayılan olarak `24` bireydir.
- İlk birey tüm özellikleri seçen temel referans kromozomdur: `[1,1,1,1,1,1,1,1,1,1]`
- Diğer bireyler rastgele `0/1` genlerden üretildi.
- Boş kromozom oluşursa en az bir özellik seçili olacak şekilde düzeltildi.

Bu yaklaşım, hem aramayı rastgele başlatır hem de tüm özellikleri kullanan bir kıyas çözümünü başlangıçta içerir.

### 4. Doğal seçilim nasıl yapıldı?

Bu projede **tournament selection** kullanıldı.

- Rastgele `3` birey seçilir.
- Uygunluğu en yüksek olan ebeveyn olarak seçilir.

Bu yöntem hem basittir hem de en iyi bireylerin sonraki nesillere aktarılma şansını artırır.

### 5. Crossover nasıl yapıldı?

Bu projede **tek nokta çaprazlama** kullanıldı.

- İki ebeveyn kromozom seçilir.
- Rastgele bir kesim noktası belirlenir.
- Bu noktadan sonra gen parçaları yer değiştirir.

Şekil için: `outputs/genetic_operations_demo.png`

### 6. Mutasyon nasıl yapıldı?

Bu projede **bit-flip mutation** kullanıldı.

- Her gen için belirli olasılıkla (`0.10`) mutasyon uygulanır.
- `1 -> 0`
- `0 -> 1`

Bu işlem çözüm uzayında çeşitlilik sağlar ve algoritmanın yerel optimumda sıkışmasını azaltır.

Şekil için: `outputs/genetic_operations_demo.png`

### 7. Uygunluk fonksiyonunu nasıl belirlediniz?

Veri dengesiz olduğu için yalnızca doğruluk kullanmak doğru olmaz. Bu yüzden uygunluk fonksiyonu şu şekilde tanımlandı:

`Fitness = 0.65 * F1 + 0.25 * Balanced Accuracy + 0.10 * Sparsity Bonus`

Burada:

- `F1`: pozitif sınıf başarısını dengeli ölçer
- `Balanced Accuracy`: sınıf dengesizliğini dikkate alır
- `Sparsity Bonus`: daha az özellikle çalışan çözümleri ödüllendirir

Yani algoritma sadece doğru sınıflandırma değil, **daha az özellikle daha iyi sonuç** arar.

### 8. GA burada optimizasyon için mi kullanıldı?

Evet. Bu projede genetik algoritma **ana sınıflandırıcı değil**, **özellik seçimi için optimizasyon yöntemi** olarak kullanıldı.

- GA: en iyi özellik alt kümesini arar
- Lojistik regresyon: seçilen özelliklerle nihai sınıflandırmayı yapar

Bu ayrımı sunumda özellikle vurgulaman faydalı olur.

## Üretilen Çıktılar

Kod çalışınca `outputs/` klasöründe şunlar oluşur:

- `fitness_progress.png`: nesillere göre en iyi ve ortalama uygunluk
- `population_convergence.png`: ilk ve son nesilde popülasyonun en iyi bireye yaklaşımı
- `chromosome_structure.png`: gen ve kromozom görseli
- `genetic_operations_demo.png`: crossover ve mutasyon örneği
- `baseline_vs_ga.png`: tüm özellikler ile GA seçili özelliklerin karşılaştırması
- `confusion_matrix.png`: son modelin karmaşıklık matrisi
- `first_generation_population.csv`: ilk neslin tüm bireyleri
- `last_generation_population.csv`: son neslin tüm bireyleri
- `generation_history.csv`: nesil bazlı özet
- `results_summary.json`: en iyi kromozom ve metrikler

## Not

Sunum başlığını değiştirmeden kullanabilirsin; ancak veri setindeki hedef değişkenin adı `Compatible` olduğu için soru gelirse "Bu veri setinde kalite/uygunluk etiketi `Compatible` sütunu ile temsil edilmiştir" demen en doğru teknik açıklama olur.
