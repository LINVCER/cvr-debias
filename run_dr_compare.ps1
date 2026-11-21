# DR vs IPS 一致性对照实验：3 配置 × 3 种子，10% 采样集
# 目的：验证 detach 口径下 ESCM²-DR 是否与 IPS 同质
$py = "C:\Users\LINVCER\AppData\Local\Programs\Python\Python312\python.exe"
Set-Location E:\BISHE
$log = "E:\BISHE\artifacts\dr_compare.log"
"" | Out-File $log -Encoding utf8

$configs = @(
    @{ exp = "dr_cmp_ips";    loss = "ips"; extra = @() },
    @{ exp = "dr_cmp_detach"; loss = "dr";  extra = @("loss.detach_imp=true") },
    @{ exp = "dr_cmp_snips";  loss = "dr";  extra = @("loss.self_normalized=true", "loss.detach_imp=false") }
)

$t0 = Get-Date
foreach ($c in $configs) {
    foreach ($s in 0..2) {
        $argv = @("-u", "-m", "src.train", "data=aliccp_10p", "model=uc_escm",
                  "loss=$($c.loss)", "exp=main", "exp.name=$($c.exp)",
                  "train.seed=$s", "train.epochs=10", "train.batch_size=16384",
                  "train.num_workers=2", "train.device=cuda") + $c.extra
        "[$(Get-Date -Format 'HH:mm:ss')] START  $($c.exp) seed$s" | Out-File $log -Append
        & $py @argv *>> $log
        "[$(Get-Date -Format 'HH:mm:ss')] DONE   $($c.exp) seed$s" | Out-File $log -Append
    }
}
"[$(Get-Date -Format 'HH:mm:ss')] === 全部完成，总耗时 $([math]::Round(((Get-Date) - $t0).TotalMinutes,1)) min ===" | Out-File $log -Append
