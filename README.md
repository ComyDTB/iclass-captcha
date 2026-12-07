# iClass 驗證碼自動填入

打開北護大 iClass 登入頁，自動幫你把驗證碼填好。**只填驗證碼，不碰帳號密碼，也不會自動登入**，你確認後自己按登入。

## 下載

到 **[Releases 頁面](../../releases/latest)**，往下找到 **Assets**，依你的裝置下載**其中一個**：

| 你用的 | 下載這個檔案 |
|---|---|
| 電腦（Google Chrome 或 Edge） | `iClass-Computer-Chrome.zip` |
| iPhone / iPad（Safari） | `iClass-Phone-Safari.user.js` |

> 手機那個檔案**不用解壓縮、不用改檔名**，直接用就好。

---

## 電腦：Google Chrome 安裝

1. 下載 `iClass-Computer-Chrome.zip`。
2. 對檔案按右鍵 →「**全部解壓縮**」。解壓縮出來是一個資料夾，**把它放在不會被刪掉的地方**（例如「文件」），之後不要移動或刪除。
3. 網址列輸入 `chrome://extensions` 按 Enter。（Edge 輸入 `edge://extensions`）
4. 右上角打開「**開發人員模式**」。
5. 按左上角「**載入未封裝項目**」，選剛剛解壓縮出來的資料夾（點進去看得到 `manifest.json` 的那一層），按「選取資料夾」。
6. 按網址列右邊的拼圖圖示，把「iClass 驗證碼」釘選起來。
7. 點圖示，貼上你的 **Gemini API key**（[在這裡免費申請](https://aistudio.google.com/apikey)），然後勾選「**AI 辨識**」。
8. 打開 iClass 登入頁，驗證碼會自動填好。

## iPhone / iPad：Safari 安裝

1. 在 App Store 搜尋並安裝免費 App「**Userscripts**」。
2. 打開 Userscripts，照畫面選一個資料夾放腳本（建議在 iCloud Drive 新增一個資料夾）。
3. 在手機 Safari 打開 [Releases 頁面](../../releases/latest)，下載 `iClass-Phone-Safari.user.js`，**存進上一步選的資料夾**。（**不要解壓縮、不要改檔名**）
4. 到「設定 → Apps → Safari → 擴充功能」，打開 **Userscripts**，並對 `iclass.ntunhs.edu.tw` 選「允許」。
5. 用 Safari 打開 iClass 登入頁，右下角會出現「⚙」，按下去貼上 **Gemini API key** 並勾選「**AI 辨識**」。

---

## 常見問題

- **要付費嗎？** 不用。Gemini API key 有免費額度。
- **一開始很不準？** 正常。開著「AI 辨識」，之後每次成功登入它都會學，越用越準。
- **提示「請開啟 AI 辨識」？** 本機還沒學會，到設定勾選「AI 辨識」即可。
- **換電腦、更新版本？** 更新時把新檔案**覆蓋到同一個資料夾**再按「重新載入」，不要按「移除」，學到的才不會不見。

更多說明（換裝置搬資料、疑難排解、運作原理、自己建置）：**[詳細說明](docs/使用說明.md)**

## 使用須知

給你自己的帳號登入用。請遵守學校規範。沒有任何保證，填錯了就自己改。專案沒有放授權條款（保留所有權利）。
