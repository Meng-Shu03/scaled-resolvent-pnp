# External and step-restricted experiments

Completed: 1140/1140; all targets met: True

Thirty independent source images; three observations per image. Restricted case uses the preselected first ten.
Confidence intervals resample source images after averaging seeds. No claim of universal performance superiority.

|Regime|Task|Method|Images|PSNR mean|SSIM mean|Output RMS to reference|Calls|Seconds|
|---|---|---|---:|---:|---:|---:|---:|---:|
|external|deblur|cold_tau0667|30|26.1824|0.777921|4.18654e-06|7486.92|7.59549|
|external|deblur|direct_tau0667|30|25.9069|0.778949|0.00916917|874.644|1.33952|
|external|deblur|reference|30|26.1826|0.777928|0|1238.56|1.89512|
|external|deblur|warm_tau0667|30|26.1822|0.777916|1.02705e-05|4047.43|5.19285|
|external|deblur|warm_tau1200|30|26.1822|0.777916|9.83988e-06|2537.07|3.55012|
|external|inpaint|cold_tau0667|30|28.4928|0.885485|5.12081e-06|7764.42|7.58418|
|external|inpaint|direct_tau0667|30|28.4576|0.885261|0.000763986|844.667|1.09409|
|external|inpaint|reference|30|28.4929|0.885484|0|1266.41|1.65981|
|external|inpaint|warm_tau0667|30|28.4928|0.885484|9.14767e-06|4851.84|5.37722|
|external|inpaint|warm_tau1200|30|28.4928|0.885484|5.24029e-06|2754.46|3.25733|
|restricted|deblur|cold_tau0400|10|25.3224|0.686119|5.03687e-06|16134.9|15.1669|
|restricted|deblur|direct_tau0400|10|26.5094|0.743437|0.0203534|690.767|1.03221|
|restricted|deblur|reference|10|25.3224|0.686122|0|29070.3|27.1786|
|restricted|deblur|warm_tau0400|10|25.3224|0.686122|2.99918e-06|6173.73|6.76671|
|restricted|inpaint|cold_tau0400|10|28.9476|0.881015|6.49282e-06|24221.2|22.1653|
|restricted|inpaint|direct_tau0400|10|28.9241|0.880975|0.000545894|890.1|1.13955|
|restricted|inpaint|reference|10|28.9478|0.881018|0|43114.2|39.159|
|restricted|inpaint|warm_tau0400|10|28.9477|0.881016|2.76315e-06|11993.3|11.6637|