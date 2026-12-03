import json
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, r"F:\ai_movie_editor")
from movie_editor.timeline import Timeline

BASE = Path(r"F:\AME_caine_003")
PARTS_DIR = BASE / "parts"
TR_DIR = BASE / "transcripts"
MANIFEST = json.loads((BASE / "narrator_all_manifest.json").read_text(encoding="utf-8"))


def fmt_srt(ms: int) -> str:
    ms = max(0, int(round(ms)))
    hh = ms // 3_600_000
    mm = (ms % 3_600_000) // 60_000
    ss = (ms % 60_000) // 1000
    ff = ms % 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ff:03d}"


# Exact natural Vietnamese subtitle cues mapped to (part_id, start_s_in_part, end_s_in_part, vi_text)
# Derived 1:1 from Whisper timestamps in ALL_SPOKEN_CUES_ENGLISH.txt, merging <0.9s trailing words cleanly
# and keeping ALL [CINEMATIC PAUSE] windows completely subtitle-free.
CUES_BY_PART: dict[str, list[tuple[float, float, str]]] = {
    "part_00_hook": [
        (0.36, 3.26, "Đừng nhẹ nhàng bước vào màn đêm tĩnh lặng ấy."),
        (4.42, 8.06, "Tuổi già phải rực cháy và gầm vang khi ngày tàn."),
        (9.60, 14.18, "Hãy vùng lên, vùng lên chống lại ánh sáng đang lụi tàn."),
        (19.00, 24.66, "Gần hai mươi năm trong điện ảnh của Christopher Nolan,"),
        (24.66, 33.96, "Sir Michael Caine hiếm khi đứng giữa tấm áp phích hay giành lấy hào quang."),
        (34.62, 41.20, "Thế nhưng, hết lần này đến lần khác, ông là nhịp tim thầm lặng giữ trọn vẹn những thế giới phi thường."),
        (41.20, 47.60, "Dù dìu người anh hùng gục ngã, đưa nhân loại vươn tới vì sao, hay đứng yên giữa giấc mơ,\nmột ánh nhìn của ông cũng nặng tựa cả giờ đối thoại."),
        (48.51, 55.28, "Giờ đây, sau sự ra đi ở tuổi 93, năm câu chuyện khó quên hé lộ vì sao\ngiọng nói của ông sẽ chẳng bao giờ phai nhòa."),
    ],
    "part_01_batman": [
        (0.00, 8.60, "Mọi huyền thoại siêu anh hùng đều cần choáng ngợp:\nhình hài áo giáp, cây cầu đổ sập và những kẻ đẩy thành phố đến hỗn loạn."),
        (9.62, 18.32, "Nhưng Nolan hiểu từ ngày đầu rằng Batman Begins sẽ rỗng tuếch\nnếu thiếu một giọng nói trong dinh thự Wayne nghe thật đến tuyệt đối."),
        (18.80, 25.22, "Khi hoàn tất kịch bản, ông không gửi qua người đưa thư trường quay hay đại diện."),
        (25.22, 35.68, "Một sáng Chủ nhật yên ả, ông tự lái xe đến tận nhà quê Michael Caine,\nbấm chuông và ngồi đợi trong bếp khi ông đọc từng trang."),
        (36.38, 45.53, "Chẳng ai hay biết cả. Sáng Chủ nhật tôi đang ở nhà,"),
        (45.53, 48.91, "chuông cửa reo lên, và Christopher Nolan đứng ngay đó."),
        (49.05, 52.05, "Cậu ấy bảo: “Tôi đang làm một bộ phim, rất muốn mời ông tham gia.”"),
        (52.05, 59.41, "Tôi biết cậu ấy từng làm vài phim nhỏ rất hay như Memento,\nnên nghĩ góp mặt một vai chắc sẽ tuyệt lắm."),
        (59.90, 62.52, "Tôi hỏi: “Phim tên gì vậy?” Cậu ấy đáp: “Batman Begins.”"),
        (63.38, 70.50, "Caine đùa rằng mình quá già để mặc áo choàng dơi,\nở tuổi 70 ông ngỡ Hollywood chỉ gọi mời một vai phụ thoáng qua."),
        (70.50, 80.03, "Nhưng Nolan hứa trao điều quý giá hơn nhiều:\nkhông phải quản gia bưng trà, mà là người cha tinh thần giữ linh hồn Bruce Wayne."),
        (80.59, 92.30, "Thay vì diễn Alfred như lão bộc yếu ớt, ông nhớ về thời trai trẻ\ntrong quân đội Anh thập niên 1950."),
        (92.30, 103.75, "Ông mượn ngữ điệu điềm tĩnh và khí phách từ một sĩ quan nghiêm khắc năm xưa\n— người chiến binh đứng cạnh đồng đội giữa làn đạn mà chẳng hề nao núng."),
        (103.75, 113.08, "Hãy xem khi dinh thự Wayne cháy rụi và Bruce sụp đổ dưới mặc cảm tội lỗi.\nNolan lùi lại, để làn khói tan dần và nhường trọn khung hình cho giọng nói của Caine."),
        (113.40, 114.95, "“Vì sao chúng ta ngã xuống, thưa cậu chủ?”"),
        (117.80, 120.85, "“Để chúng ta học cách tự đứng dậy.”"),
        (123.65, 125.45, "“Ông vẫn chưa từ bỏ tôi sao?”"),
        (127.83, 128.80, "“Không bao giờ.”"),
        (129.25, 134.33, "Trong The Dark Knight năm 2008, Nolan giao cho Caine một sự thật còn nghiệt ngã hơn."),
        (135.01, 141.80, "Khi Gotham quay cuồng trước kẻ ác không thể thương lượng,\nchính Alfred — bên ly cà phê sáng bình yên —"),
        (141.80, 150.33, "đã bước qua nỗi ám ảnh của Bruce bằng câu chuyện ngụ ngôn ám ảnh từ quá khứ,\nnhắc ta rằng có những thế lực hỗn mang chẳng thể dùng lý lẽ."),
        (151.25, 158.56, "Bởi có những kẻ chẳng tìm kiếm điều gì hợp lý như tiền bạc."),
        (159.28, 163.29, "Chúng không thể bị đe dọa, thuyết phục hay thương lượng."),
        (164.01, 166.81, "Có những kẻ... chỉ muốn nhìn cả thế giới bốc cháy."),
        (167.12, 174.54, "Bốn năm sau trong The Dark Knight Rises,\nchính tình yêu ấy buộc Alfred phải làm điều dũng cảm nhất: bước đi."),
        (175.56, 183.47, "Nhìn Bruce lao lại vào cuộc chiến với cơ thể tàn tạ,\nngười từng thề không bỏ rơi cậu từ chối tiếp tay cho cái chết ấy."),
        (184.06, 186.25, "“Ta đã khâu vết thương cho cậu, nắn lại xương cho cậu.”"),
        (186.84, 190.92, "“Nhưng ta sẽ không chôn cất cậu. Ta đã chôn quá đủ người nhà Wayne rồi.”"),
        (192.04, 193.00, "“Ông bỏ tôi đi sao?”"),
        (193.14, 197.14, "“Nhưng làm vậy có khi lại cứu được mạng sống của cậu.”"),
        (198.42, 201.34, "“Và điều đó quan trọng hơn nhiều.”"),
        (206.14, 207.45, "“Tạm biệt, Alfred.”"),
        (213.50, 225.24, "Caine chưa bao giờ cầu xin sự thương hại từ ống kính.\nDù gục khóc trước bia mộ nhà Wayne hay nhận ra Bruce nơi quán cà phê nắng Florence,"),
        (225.24, 236.62, "tài năng của ông nằm trọn trong sự tiết chế.\nKhông diễn văn hùng hồn — chỉ một cái gật đầu khẽ và sự bình yên của người cha đã tròn bổn phận."),
    ],
    "part_02_interstellar": [
        (0.00, 13.06, "Nếu Alfred dành ba bộ phim để canh giữ lương tri một con người,\nNolan lại trao cho Michael Caine gánh nặng lớn hơn thế gấp bội vào năm 2014."),
        (13.06, 26.48, "Trong Interstellar, Trái Đất đang ngạt thở dưới dịch bệnh và bụi mù.\nCaine vào vai Giáo sư John Brand — nhà vật lý dẫn dắt NASA hứa hẹn tương lai giữa các vì sao."),
        (27.20, 38.68, "Hãy nhìn cách Nolan mở đầu sự cấp bách của Brand.\nTrước khi Cooper rời bệ phóng, Caine nói về diệt vong bằng sự tỉnh táo lạnh buốt đến đau lòng."),
        (40.40, 44.30, "“Chúng ta không sinh ra để cứu lấy thế giới này. Chúng ta phải rời bỏ nó.”"),
        (50.13, 57.80, "Tàu Ranger. Những mảnh ghép cuối cho con tàu vạn năng trên quỹ đạo:\nEndurance, chuyến viễn chinh cuối cùng."),
        (58.95, 62.23, "“Ông đã cử người ra ngoài đó để tìm một ngôi nhà mới sao?”"),
        (62.38, 75.53, "Để gắn kết các phi hành gia qua khoảng cách vô tận,\nNolan tìm về bài thơ năm 1947 của Dylan Thomas: Do Not Go Gentle into That Good Night."),
        (75.53, 89.88, "Phần lớn diễn viên sẽ gầm vang những câu thơ trên tiếng động cơ tên lửa.\nCaine làm điều ngược lại — điềm tĩnh, mỏi mệt, như đang cầu xin thời gian ngừng trôi."),
        (90.86, 93.76, "“Đừng nhẹ nhàng bước vào màn đêm tĩnh lặng ấy.”"),
        (94.92, 98.56, "“Tuổi già phải rực cháy và gầm vang khi ngày tàn.”"),
        (100.10, 104.68, "“Hãy vùng lên, vùng lên chống lại ánh sáng đang lụi tàn.”"),
        (106.12, 116.62, "“Dù bậc hiền triết cuối đời biết bóng tối là lẽ thường,\nvì lời họ chẳng thể chẻ đôi tia chớp, họ vẫn không cam lòng bước vào màn đêm.”"),
        (117.70, 121.68, "“Hãy vùng lên, vùng lên chống lại ánh sáng đang lụi tàn.”"),
        (126.50, 135.96, "Nhưng điều khiến Giáo sư Brand ám ảnh mãi không phải vinh quang — mà là ân hận.\nSuốt nhiều thập kỷ, ông biết phương trình trọng lực không thể giải từ Trái Đất."),
        (136.32, 148.50, "Không có dữ liệu từ trong hố đen, ông đã đẩy chính con gái mình ra khoảng không\ntheo đuổi một cuộc giải cứu mà thâm tâm ông hiểu sẽ chẳng bao giờ thành."),
        (148.92, 160.22, "Khi thân xác tàn tạ trên giường bệnh cạnh Murph,\nCaine trút bỏ mọi hào quang học giả, chỉ còn lại một ông lão cầu xin sự thứ tha."),
        (161.07, 163.07, "“Hãy để anh con...”"),
        (166.03, 169.28, "“Chúng ta sẽ quay trở lại.” — “Con tin vậy, thưa Giáo sư.”"),
        (170.75, 172.41, "“Hãy tha thứ cho ta.”"),
        (173.07, 174.90, "“Không có gì cần phải tha thứ cả.”"),
        (182.88, 196.13, "Khi Sir Michael Caine qua đời vào tháng 12 năm 2026,\nbạn diễn Topher Grace đã chia sẻ lại chính bài thơ Dylan Thomas để tưởng nhớ ông."),
        (197.16, 204.24, "Một khổ thơ tĩnh lặng đã vượt xa khoa học viễn tưởng,\ntrở thành giai điệu để hàng triệu khán giả nhớ về người nghệ sĩ không chịu khuất phục lặng lẽ."),
    ],
    "part_03_inception": [
        (0.00, 12.10, "Không phải khoảnh khắc nào của Michael Caine trong phim Nolan cũng gắn với nước mắt.\nĐôi khi đóng góp lớn nhất của ông là sự rành mạch đầy vững chãi,"),
        (12.54, 16.50, "cộng thêm một chi tiết hậu trường đủ khép lại cả thập kỷ tranh luận."),
        (17.24, 32.02, "Trong Inception năm 2010, Caine đóng Giáo sư Stephen Miles,\nngười thầy giữ nhịp tỉnh táo giữa khi cả thế giới lao vào những thành phố gấp trong mơ."),
        (32.95, 37.95, "“Hãy quay về với thực tại đi, Dom. Xin con đấy, thực tại.”"),
        (39.77, 45.41, "“Lũ trẻ — cháu của ta — đang chờ cha chúng trở về nhà. Đó mới là thực tại của chúng.”"),
        (46.25, 58.27, "Nhưng ngoài đời, chính Caine cũng lạc lối giữa mê cung của Nolan.\nNhiều năm sau, trên sân khấu Film4 Summer Screen tại London năm 2018,"),
        (58.99, 68.83, "ông bật cười thú nhận điều xảy ra sáng đầu tiên đọc kịch bản —\nvà tiết lộ quy tắc bí mật Christopher Nolan trao riêng cho ông."),
        (70.32, 75.68, "Tôi bảo cậu ấy: “Tôi chẳng hiểu đâu là giấc mơ nữa.”"),
        (76.54, 81.00, "“Khi nào thì là mơ, còn khi nào thì là thực tại?”"),
        (82.10, 85.54, "Nolan đáp: “Vâng, cứ cảnh nào có ông xuất hiện, đó chính là thực tại.”"),
        (87.02, 92.36, "Thế nên nhớ kỹ nhé: hễ có tôi trong cảnh thì đó là đời thật.\nKhông có tôi thì là giấc mơ."),
        (93.20, 95.24, "Và với tôi, tất cả như một giấc mơ đẹp. Cảm ơn các bạn."),
        (100.00, 106.20, "Hãy dừng lại một giây để thấy lời chỉ dẫn bí mật ấy\nthay đổi 90 giây cuối của Inception thế nào."),
        (106.54, 119.34, "Hơn mười năm, khán giả dõi theo con quay kim loại xoay tròn trên bàn gỗ,\ntranh cãi xem liệu nó có đổ xuống hay mãi quay trong cõi vô định."),
        (119.34, 131.38, "Thế nhưng, đứng ngay tại cửa hải quan Los Angeles\nvà đợi cạnh hai đứa trẻ dưới nắng sân vườn chính là Stephen Miles."),
        (131.38, 136.46, "Theo đúng quy tắc Nolan đặt ra cho người bạn già:\nsự hiện diện của Caine chỉ mang một đáp án — Dom Cobb đã thật sự về nhà."),
        (137.88, 140.59, "“Chào mừng về nhà, anh Cobb.” — “Cảm ơn anh.”"),
        (142.65, 149.37, "“Nhìn xem ai về kìa.”"),
    ],
    "part_04_prestige": [
        (0.00, 12.32, "Trước những giấc mơ, vũ trụ hay Gotham,\nChristopher Nolan và Michael Caine cùng tạo nên một câu chuyện sắc lẹm về nỗi ám ảnh:\nThe Prestige năm 2006."),
        (13.14, 25.28, "Ở đây, Caine vào vai John Cutter — người thợ thiết kế ảo thuật lão luyện\nđứng sau cánh gà khi hai đối thủ trẻ tự hủy hoại đời nhau vì tiếng vỗ tay."),
        (25.28, 37.88, "Cutter ấm áp, sắc sảo và điềm nhiên\n— bậc trưởng bối yêu vẻ đẹp chân chính của phép màu nhưng từ chối đánh đổi nhân tính."),
        (37.88, 44.24, "Và ngay từ khung hình đầu, Nolan trao micro cho Caine\nđể giải mã cấu trúc của mọi bộ phim họ từng làm chung."),
        (44.88, 48.38, "“Mỗi màn ảo thuật vĩ đại đều gồm ba phần, hay ba hồi.”"),
        (49.59, 54.95, "“Phần đầu gọi là Lời Hứa — ảo thuật gia cho bạn xem một vật bình thường:”"),
        (55.95, 58.45, "“một cỗ bài, chú chim, hay một con người.”"),
        (59.38, 65.09, "“Nhưng bạn chưa vỗ tay vội, bởi làm biến mất một thứ thôi là chưa đủ.”"),
        (66.39, 68.97, "“Bạn phải mang nó quay trở về.”"),
        (70.89, 80.22, "“Bởi vậy mỗi màn ảo thuật đều cần hồi thứ ba — phần khó nhất,\nphần mà chúng tôi gọi là Đỉnh Cao.”"),
        (84.88, 95.11, "Đứng chung sân khấu với Michael Caine để lại dấu ấn trọn đời\ncho mọi diễn viên trẻ may mắn bắt gặp ánh mắt ông. Nhớ về ông tháng 12 năm 2026,"),
        (95.88, 111.97, "bạn diễn Hugh Jackman thú nhận đóng đối diện Caine là cuộc chiến giữ mình trong vai\n— vì chỉ cần nhìn cách ông lắng nghe và làm chủ từng âm tiết cũng đủ khiến ta lặng người."),
        (111.97, 118.11, "Khi bi kịch khép lại quanh cơn điên của Angier,\nchính Cutter là người thốt lên sự thật cay đắng."),
        (119.21, 124.67, "“Cậu đi nửa vòng trái đất. Cậu vung cả gia tài.”"),
        (128.13, 132.95, "“Cậu đã làm những chuyện kinh khủng. Thật sự kinh khủng, Robert.”"),
        (134.95, 139.05, "“Tất cả rốt cuộc chẳng vì điều gì cả. Chẳng vì gì hết.”"),
    ],
    "part_05_tenet": [
        (0.00, 13.24, "Tám bộ phim. Gần tròn hai thập kỷ.\nQua hầu như mọi chương lớn trong sự nghiệp Nolan từ năm 2005, khán giả quen với một điều chắc chắn:"),
        (13.24, 19.90, "sớm muộn gì Sir Michael Caine cũng bước vào khung hình,\nchỉnh lại cổ áo và khiến cả căn phòng lặng xuống."),
        (20.62, 31.92, "Khi Tenet ra mắt năm 2020, Caine chỉ góp mặt đúng một cảnh dài ba phút\ntrong vai Sir Michael Crosby — điệp viên Anh sắc sảo tại câu lạc bộ London."),
        (32.32, 37.86, "Thoạt nhìn, cảnh ấy tựa cái nháy mắt duyên dáng:\nlịch lãm, hóm hỉnh và đậm chất Caine không thể nhầm lẫn."),
        (38.50, 41.30, "“Tôi đoán mình đang dùng ngân sách eo hẹp.” — “Cứu thế giới trước, rồi ta quyết toán sau.”"),
        (42.68, 44.78, "“Tôi giới thiệu cho anh một tiệm may nhé?”"),
        (45.76, 51.22, "“Người Anh các ông không độc quyền tính kiêu kỳ đâu.” — “Không độc quyền, chỉ giữ cổ phần chi phối thôi.”"),
        (52.64, 55.64, "“Ông gói phần đó mang về giúp tôi được chứ?” — “Tất nhiên là không.”"),
        (56.94, 57.90, "“Tạm biệt, Sir Michael.”"),
        (64.50, 77.88, "Năm 2020, “Tạm biệt, Sir Michael” nghe chẳng khác nào câu chào lịch sự sau bữa trưa.\nNhưng hôm nay, khi biết Tenet là lần xuất hiện cuối cùng của ông trong phim Nolan,"),
        (77.88, 84.52, "ba chữ giản dị ấy bỗng nghẹn lại như một lời tiễn biệt chẳng ai viết trước."),
        (85.22, 93.14, "Sau khi ông ra đi ở tuổi 93, Nolan chia sẻ lời tri ân sâu sắc\nhé lộ bí mật đằng sau tình bạn 20 năm của họ:"),
        (94.40, 105.14, "trong suốt tám bộ phim, Caine chưa bao giờ xin quay lại đúp thứ hai.\nĐược biết Michael, Nolan viết, chỉ đơn giản là được sưởi ấm dưới ánh sáng của niềm may mắn."),
        (105.98, 117.04, "Nhiều năm trước khi tuổi nghỉ hưu cận kề, chính Caine còn nhẹ nhàng khuyên Nolan\nhãy làm một bộ phim không có ông — chuẩn bị sẵn cho ngày ông không thể tới trường quay."),
        (117.97, 126.71, "“Tên thật của tôi là Maurice Micklewhite — tên cha tôi.\nĐó là lý do tôi giữ lại nó, và hôm nay thật đặc biệt khi tên cha tôi được xướng lên.”"),
        (127.15, 129.30, "“Và tất cả như một giấc mơ đẹp đối với tôi. Xin cảm ơn.”"),
        (137.50, 148.50, "Ông chưa bao giờ cần bài độc thoại vang dội nhất rạp phim để làm chủ căn phòng.\nÔng chỉ cần một ánh nhìn chân thành, và một câu nói thốt ra trọn vẹn từng âm tiết."),
    ],
    "part_06_ending": [
        (0.00, 11.22, "Hơn tám thập kỷ — từ khu chợ cá Đông London đến đỉnh cao điện ảnh hiện đại,\nSir Michael Caine chứng minh sự vĩ đại trên màn ảnh chưa từng đo bằng âm lượng."),
        (11.70, 25.22, "Dù nâng người anh hùng gục ngã từ tro tàn, khẩn cầu nhân loại đừng lùi bước vào màn đêm,\nhay đứng nơi bìa giấc mơ báo tin đã về nhà, ông đã thổi linh hồn vào mọi câu chuyện."),
        (26.07, 29.09, "“Để chúng ta học cách tự đứng dậy.”"),
        (29.53, 30.25, "“Không bao giờ.”"),
        (30.85, 35.43, "“Hãy vùng lên, vùng lên chống lại ánh sáng đang lụi tàn.”"),
        (35.62, 40.96, "“Hễ có tôi trong cảnh thì đó là đời thật. Không có tôi thì là giấc mơ.”"),
        (41.69, 42.50, "“Tạm biệt, Sir Michael.”"),
        (52.25, 56.25, "Cảm ơn ông vì từng khoảnh khắc không thể nào quên, Sir Michael. Hãy yên nghỉ nhé."),
    ],
}


def write_srt(path: Path, cues: list[tuple[float, float, str]]) -> None:
    blocks = []
    for idx, (s, e, txt) in enumerate(cues, 1):
        blocks.append(f"{idx}\n{fmt_srt(int(round(s * 1000)))} --> {fmt_srt(int(round(e * 1000)))}\n{txt}\n")
    path.write_text("\n".join(blocks), encoding="utf-8")


def main():
    summary = json.loads((BASE / "parts_timeline_summary.json").read_text(encoding="utf-8"))
    master_cues: list[tuple[float, float, str]] = []
    offset_s = 0.0
    for part_info in summary:
        pid = part_info["part_id"]
        cues = CUES_BY_PART[pid]
        srt_path = PARTS_DIR / pid / "out" / "script_vi.srt"
        write_srt(srt_path, cues)
        for s, e, txt in cues:
            master_cues.append((offset_s + s, offset_s + e, txt))
        print(f"{pid}: wrote {len(cues)} VI cues (part offset {offset_s:.3f}s, dur {part_info['duration_s']}s)")
        offset_s += float(part_info["duration_s"])

    final_dir = BASE / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    master_srt = final_dir / "master_subtitles_vi.srt"
    write_srt(master_srt, master_cues)
    print(f"MERGED MASTER SRT: {master_srt} ({len(master_cues)} cues covering {offset_s:.3f}s)")


if __name__ == "__main__":
    main()
